"""
Still render of a 3D model (GLB / glTF / OBJ / STL / PLY) — no GPU, no
browser: trimesh loads the mesh, numpy projects it, Pillow paints the faces
back-to-front with studio lighting (key + fill + rim + ambient) at a 3/4
angle. Texture colour is sampled per face at its UV centroid.

POST /render-model-preview {url, size?, background?: 'transparent'|'brand'}
→ PNG. Used by Ropewalk for 3D thumbnails and link-preview cards; the caller
stores the PNG on its CDN (provider render links expire).
"""
import io
import math
import os
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ssrf_guard import safe_get, is_reference_container
from . import common as c

MAX_MODEL_BYTES = 120 * 1024 * 1024
MAX_FACES = 400_000
EXTENSIONS = {"glb", "gltf", "obj", "stl", "ply", "off"}


def download_model(url):
    """Path of the downloaded model in a temp dir (caller removes the dir), or raise."""
    ext = url.split("?")[0].rsplit(".", 1)[-1].lower()
    if ext not in EXTENSIONS:
        raise ValueError("unsupported model format")
    tmpdir = tempfile.mkdtemp(prefix="ogmodel-")
    path = os.path.join(tmpdir, f"model.{ext}")
    r = safe_get(url, timeout=30, stream=True)
    r.raise_for_status()
    size = 0
    with open(path, "wb") as f:
        for chunk in r.iter_content(512 * 1024):
            size += len(chunk)
            if size > MAX_MODEL_BYTES:
                shutil.rmtree(tmpdir, ignore_errors=True)
                raise ValueError("model too large")
            f.write(chunk)
    if is_reference_container(path):
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise ValueError("not a model file")
    return tmpdir, path


def _face_colors(mesh):
    """RGB per face (0..1)."""
    n = len(mesh.faces)
    default = np.tile(np.array([0.78, 0.80, 0.80]), (n, 1))
    vis = getattr(mesh, "visual", None)
    try:
        if vis is not None and vis.kind == "texture" and getattr(vis, "uv", None) is not None:
            mat = vis.material
            tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if tex is not None:
                img = np.asarray(tex.convert("RGB"), dtype=np.float32) / 255.0
                uv = np.asarray(vis.uv)[mesh.faces].mean(axis=1)
                u = np.clip(uv[:, 0] % 1.0, 0, 1)
                v = np.clip(1.0 - (uv[:, 1] % 1.0), 0, 1)
                px = (u * (img.shape[1] - 1)).astype(int)
                py = (v * (img.shape[0] - 1)).astype(int)
                return img[py, px]
            base = getattr(mat, "baseColorFactor", None)
            if base is not None:
                return np.tile(np.asarray(base[:3], dtype=np.float32) / (255.0 if max(base[:3]) > 1 else 1.0), (n, 1))
        if vis is not None and vis.kind in ("face", "vertex"):
            fc = np.asarray(vis.face_colors, dtype=np.float32)[:, :3] / 255.0
            if len(fc) == n:
                return fc
    except Exception:
        pass
    return default


def _load_mesh(path):
    import trimesh
    loaded = trimesh.load(path, force="scene", process=False)
    meshes = []
    for geom_name, geom in loaded.geometry.items():
        if not hasattr(geom, "faces") or len(geom.faces) == 0:
            continue
        # Apply the node transforms the scene graph gives this geometry.
        for node in loaded.graph.geometry_nodes.get(geom_name, [None]):
            g = geom.copy()
            if node is not None:
                transform, _ = loaded.graph[node]
                g.apply_transform(transform)
            meshes.append(g)
    if not meshes:
        raise ValueError("no faces")
    verts, faces, colors, offset = [], [], [], 0
    for m in meshes:
        verts.append(np.asarray(m.vertices, dtype=np.float64))
        faces.append(np.asarray(m.faces) + offset)
        colors.append(_face_colors(m))
        offset += len(m.vertices)
    return np.vstack(verts), np.vstack(faces), np.vstack(colors)


def _rotation(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return rx @ ry


def render_model(path, size=1024, background="transparent", yaw=-35.0, pitch=22.0):
    verts, faces, colors = _load_mesh(path)
    if len(faces) > MAX_FACES:  # keep the paint time bounded: an even subsample
        keep = np.linspace(0, len(faces) - 1, MAX_FACES).astype(int)
        faces, colors = faces[keep], colors[keep]
    # Normalise: centre on the bounding box, fit a unit sphere.
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    verts = (verts - (lo + hi) / 2) / max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
    # Show the long side: a model deeper (z) than wide (x) is turned a quarter first.
    ext = hi - lo
    base_yaw = 90.0 if ext[2] > ext[0] * 1.2 else 0.0
    v = verts @ _rotation(base_yaw + yaw, pitch).T
    tri = v[faces]                                   # (F, 3, 3)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lens = np.linalg.norm(normals, axis=1)
    ok = lens > 1e-12
    tri, normals, colors, lens = tri[ok], normals[ok], colors[ok], lens[ok]
    normals = normals / lens[:, None]
    # Perspective camera on +z looking at the origin.
    cam = 3.2
    ss = 2  # supersample
    S = size * ss
    zc = cam - tri[..., 2]
    f = S * 0.5 / math.tan(math.radians(17))
    px = S / 2 + tri[..., 0] * f / zc
    py = S / 2 - tri[..., 1] * f / zc
    # Back-face culling (view direction from the face to the camera).
    centers = tri.mean(axis=1)
    view = np.array([0, 0, cam]) - centers
    facing = (normals * view).sum(axis=1) > 0
    # Models with inconsistent winding would lose half their faces: then keep
    # all and flip normals towards the camera instead.
    if facing.mean() < 0.35:
        facing[:] = True
    normals = np.where(((normals * view).sum(axis=1) > 0)[:, None], normals, -normals)
    # Studio lighting.
    def light(d):
        d = np.asarray(d, dtype=float)
        return np.clip((normals * (d / np.linalg.norm(d))).sum(axis=1), 0, 1)
    shade = 0.32 + 0.62 * light([-0.5, 0.8, 0.9]) + 0.22 * light([0.9, 0.2, 0.4]) + 0.28 * light([0.2, 0.6, -1.0]) ** 2
    rgb = np.clip(colors * shade[:, None] * 1.05, 0, 1)
    # Painter's order: camera on +z, so ascending z = farthest first.
    order = np.nonzero(facing)[0]
    order = order[np.argsort(centers[order, 2])]
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cols = (rgb * 255).astype(np.uint8)
    for i in order:
        draw.polygon([(px[i, 0], py[i, 0]), (px[i, 1], py[i, 1]), (px[i, 2], py[i, 2])],
                     fill=(int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2]), 255))
    img = img.resize((size, size), Image.LANCZOS)
    # Soft contact shadow under the model.
    alpha = img.getchannel("A")
    bbox = alpha.getbbox()
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    if background == "brand":
        out = c.vertical_gradient(size, size, (20, 34, 34), c.BG_BOTTOM).convert("RGBA")
    if bbox:
        sw = int((bbox[2] - bbox[0]) * 0.7)
        sh = max(10, int(sw * 0.12))
        shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        cx = (bbox[0] + bbox[2]) // 2
        ImageDraw.Draw(shadow).ellipse((cx - sw // 2, bbox[3] - sh // 2, cx + sw // 2, bbox[3] + sh // 2), fill=(0, 0, 0, 90))
        out.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(sh)))
    out.alpha_composite(img)
    return out


def render_model_png(url, size=1024, background="transparent"):
    tmpdir, path = download_model(url)
    try:
        img = render_model(path, size=size, background=background)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()
