"""
Lucide icons on OG cards — the same icons and stroke style as ropewalk.ai.

The SVGs in og/assets/lucide/ are the official ones from lucide-static at the
version the front pins (lucide-vue-next 0.577.0), unchanged; LICENSE next to
them is Lucide's ISC licence. They are stroke-only on a 24×24 grid
(stroke-width 2, round caps and joins). This module draws them without an SVG
library: every element (path with M/L/H/V/C/S/Q/T/A/Z, circle, ellipse, rect
with rx, line, polyline, polygon) is flattened to polylines and stroked with
round joins and caps on a supersampled canvas, then downsampled.

    icon("life-buoy", 160, colour)              → RGBA image 160×160
    icon("play", 64, colour, fill=colour)       → filled variant (badges)
"""
import math
import os
import re
from functools import lru_cache
from xml.etree import ElementTree

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ICON_DIR = os.path.join(HERE, "assets", "lucide")
SS = 8  # supersampling factor

_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_CMD = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)")


def _arc_numbers(s):
    """Arc parameters: flags may be written without separators ("0 011 2")."""
    out, i = [], 0
    s = s.strip()
    while i < len(s):
        if s[i] in " ,\t\n":
            i += 1
            continue
        if len(out) % 7 in (3, 4) and s[i] in "01":
            out.append(float(s[i]))
            i += 1
            continue
        m = _NUM.match(s, i)
        if not m:
            break
        out.append(float(m.group()))
        i = m.end()
    return out


def _arc_points(x1, y1, rx, ry, phi, fa, fs, x2, y2, steps=24):
    """SVG endpoint arc → points (F.6.5 conversion to centre parameterisation)."""
    if rx == 0 or ry == 0:
        return [(x2, y2)]
    rx, ry = abs(rx), abs(ry)
    p = math.radians(phi)
    cp, sp = math.cos(p), math.sin(p)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    lam = (x1p ** 2) / (rx ** 2) + (y1p ** 2) / (ry ** 2)
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if fa == fs:
        co = -co
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx = cp * cxp - sp * cyp + (x1 + x2) / 2
    cy = sp * cxp + cp * cyp + (y1 + y2) / 2

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not fs and dt > 0:
        dt -= 2 * math.pi
    elif fs and dt < 0:
        dt += 2 * math.pi
    n = max(4, int(abs(dt) / (2 * math.pi) * 48))
    pts = []
    for i in range(1, n + 1):
        t = t1 + dt * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cp * x - sp * y + cx, sp * x + cp * y + cy))
    return pts


def _bezier(p0, p1, p2, p3, steps=16):
    out = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1 - t
        out.append((mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t ** 3 * p3[0],
                    mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t ** 3 * p3[1]))
    return out


def path_polylines(d):
    """Flatten an SVG path to a list of (points, closed) polylines."""
    polys, cur, start = [], [], (0.0, 0.0)
    x = y = 0.0
    last_ctrl = None
    last_cmd = ""

    def flush(closed=False):
        nonlocal cur
        if len(cur) >= 1:
            polys.append((cur, closed))
        cur = []

    for cmd, args in _CMD.findall(d):
        nums = _arc_numbers(args) if cmd in "Aa" else [float(n) for n in _NUM.findall(args)]
        rel = cmd.islower()
        C = cmd.upper()
        if C == "Z":
            if cur:
                cur.append(start)
            flush(True)
            x, y = start
            cur = []
            last_ctrl, last_cmd = None, "Z"
            continue
        size = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}[C]
        groups = [nums[i:i + size] for i in range(0, len(nums), size)] or [[]]
        for gi, g in enumerate(groups):
            if len(g) < size:
                break
            if C == "M":
                nx, ny = (x + g[0], y + g[1]) if rel else (g[0], g[1])
                if gi == 0:
                    flush()
                    cur = [(nx, ny)]
                    start = (nx, ny)
                else:
                    cur.append((nx, ny))
                x, y = nx, ny
                last_ctrl = None
            elif C == "L":
                x, y = (x + g[0], y + g[1]) if rel else (g[0], g[1])
                cur.append((x, y))
                last_ctrl = None
            elif C == "H":
                x = x + g[0] if rel else g[0]
                cur.append((x, y))
                last_ctrl = None
            elif C == "V":
                y = y + g[0] if rel else g[0]
                cur.append((x, y))
                last_ctrl = None
            elif C in "CS":
                if C == "C":
                    c1 = (x + g[0], y + g[1]) if rel else (g[0], g[1])
                    c2 = (x + g[2], y + g[3]) if rel else (g[2], g[3])
                    end = (x + g[4], y + g[5]) if rel else (g[4], g[5])
                else:
                    c1 = (2 * x - last_ctrl[0], 2 * y - last_ctrl[1]) if last_ctrl and last_cmd in "CS" else (x, y)
                    c2 = (x + g[0], y + g[1]) if rel else (g[0], g[1])
                    end = (x + g[2], y + g[3]) if rel else (g[2], g[3])
                cur.extend(_bezier((x, y), c1, c2, end))
                last_ctrl = c2
                x, y = end
            elif C in "QT":
                if C == "Q":
                    q = (x + g[0], y + g[1]) if rel else (g[0], g[1])
                    end = (x + g[2], y + g[3]) if rel else (g[2], g[3])
                else:
                    q = (2 * x - last_ctrl[0], 2 * y - last_ctrl[1]) if last_ctrl and last_cmd in "QT" else (x, y)
                    end = (x + g[0], y + g[1]) if rel else (g[0], g[1])
                c1 = (x + 2 / 3 * (q[0] - x), y + 2 / 3 * (q[1] - y))
                c2 = (end[0] + 2 / 3 * (q[0] - end[0]), end[1] + 2 / 3 * (q[1] - end[1]))
                cur.extend(_bezier((x, y), c1, c2, end))
                last_ctrl = q
                x, y = end
            elif C == "A":
                end = (x + g[5], y + g[6]) if rel else (g[5], g[6])
                cur.extend(_arc_points(x, y, g[0], g[1], g[2], int(g[3]), int(g[4]), end[0], end[1]))
                x, y = end
                last_ctrl = None
            last_cmd = C
    flush()
    return polys


def _ellipse(cx, cy, rx, ry, n=64):
    pts = [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return pts + [pts[0]]


def _rect(x, y, w, h, rx, ry):
    if not rx and not ry:
        p = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        return p + [p[0]]
    rx = min(rx or ry, w / 2)
    ry = min(ry or rx, h / 2)
    d = (f"M{x + rx},{y} H{x + w - rx} A{rx},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} "
         f"A{rx},{ry} 0 0 1 {x + w - rx},{y + h} H{x + rx} A{rx},{ry} 0 0 1 {x},{y + h - ry} "
         f"V{y + ry} A{rx},{ry} 0 0 1 {x + rx},{y} Z")
    return path_polylines(d)[0][0]


@lru_cache(maxsize=64)
def load(name):
    """(polylines, stroke_width) of a vendored icon on its 24 grid."""
    path = os.path.join(ICON_DIR, f"{name}.svg")
    with open(path, encoding="utf-8") as f:
        text = re.sub(r"<!--.*?-->", "", f.read(), flags=re.S)
    root = ElementTree.fromstring(text)
    sw = float(root.get("stroke-width", 2))
    polys = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        g = lambda k, default=0.0: float(el.get(k, default) or default)  # noqa: E731
        if tag == "path":
            polys.extend(path_polylines(el.get("d", "")))
        elif tag == "circle":
            polys.append((_ellipse(g("cx"), g("cy"), g("r"), g("r")), True))
        elif tag == "ellipse":
            polys.append((_ellipse(g("cx"), g("cy"), g("rx"), g("ry")), True))
        elif tag == "rect":
            polys.append((_rect(g("x"), g("y"), g("width"), g("height"), g("rx"), g("ry")), True))
        elif tag == "line":
            polys.append(([(g("x1"), g("y1")), (g("x2"), g("y2"))], False))
        elif tag in ("polyline", "polygon"):
            nums = [float(n) for n in _NUM.findall(el.get("points", ""))]
            pts = list(zip(nums[0::2], nums[1::2]))
            if tag == "polygon" and pts:
                pts.append(pts[0])
            polys.append((pts, tag == "polygon"))
    return polys, sw


def icon(name, size, colour, fill=None, stroke_scale=1.0):
    """The icon as an RGBA image of size×size: Lucide's stroke (2 on the 24
    grid, round caps and joins) scaled with the icon, in `colour`; `fill`
    paints closed shapes too (used for the play badge)."""
    polys, sw = load(name)
    S = size * SS
    k = S / 24.0
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = max(1, int(round(sw * k * stroke_scale)))
    col = tuple(colour) + ((255,) if len(colour) == 3 else ())
    if fill is not None:
        fcol = tuple(fill) + ((255,) if len(fill) == 3 else ())
        for pts, closed in polys:
            if closed and len(pts) >= 3:
                d.polygon([(px * k, py * k) for px, py in pts], fill=fcol)
    r = w / 2
    for pts, _closed in polys:
        sp = [(px * k, py * k) for px, py in pts]
        if len(sp) == 1 or (len(sp) == 2 and sp[0] == sp[1]) or all(p == sp[0] for p in sp):
            # Lucide draws dots as zero-length strokes ("v.01"): a round cap.
            x0, y0 = sp[0]
            d.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=col)
            continue
        d.line(sp, fill=col, width=w, joint="curve")
        for x0, y0 in (sp[0], sp[-1]):
            d.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=col)
    return img.resize((size, size), Image.LANCZOS)
