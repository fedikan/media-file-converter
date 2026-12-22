# CLAUDE.md

## What this is

Flask + ffmpeg/OpenCV/Pillow media converter used by **both** Ropewalk (agents service `VIDEO_PROCESSING_URL`, back's file/OG pipelines) and the Aiphoria project. Runs on the shared prod server as container **`aiphoria_audio_converter`** (port 5000, bound to 127.0.0.1 on the host; other containers reach it via the docker network).

**Because it is shared, every route/field change must be additive and backward-compatible.**

## Deploy

Push to `master` → GitHub Action `AIPHORIA_CONVERTER_DEPLOY` SSHes to the prod server, `git pull` in `~/aiphoria/audio-converter`, `docker-compose up -d --build --force-recreate`. GitHub repo is `fedikan/aiphoria-audio-converter` (this checkout's remote `fedikan/media-file-converter` redirects there). Note: every push restarts the shared container — batch changes when possible.

## Testing

`tests/smoke.sh` — end-to-end suite (fixtures generated with local ffmpeg, `docker cp`'d into the container because the SSRF guard correctly blocks private-network URLs). URL-taking endpoints accept container-local paths ONLY with `CONVERTER_ALLOW_LOCAL_PATHS=1` (smoke container only — never in prod, it would let any caller make ffmpeg read files off the box).

`tests/test_ssrf_guard.py` — unit tests for `ssrf_guard.py` (`python -m unittest discover -s tests`, needs `requests`): private/scheme refusal, the connection pinned to the checked IP (DNS rebinding), playlist / concat / SDP detection. Downloads are refused when the bytes are a playlist or reference list, and saved only under plain media extensions, because ffmpeg follows the URLs inside those with no guard.

```bash
docker build -t converter-smoke .
docker run -d --name converter-smoke-test -e CONVERTER_ALLOW_LOCAL_PATHS=1 -p 127.0.0.1:5999:5000 converter-smoke
CONTAINER=converter-smoke-test BASE_URL=http://127.0.0.1:5999 ./tests/smoke.sh
```

`tests/test_documents.py` — document routes (`python -m unittest tests.test_documents`, needs pango; easiest inside the built image).

`tests/test_app_upload.py` — image stack + upload cap (needs requirements.txt; markitdown is lazy-imported): Pillow's libwebp ≥ 1.3.2 and OpenCV ≥ 4.8.1 (CVE-2023-4863 — never pin Pillow/OpenCV back below that), WebP/HEIF/OpenCV round trips, `/convert-image`, and the 413 from `MAX_CONTENT_LENGTH` (`CONVERTER_MAX_CONTENT_MB`, default 512 — just above the host nginx 500M upload cap that bounds back's forwarded uploads; raise it, don't remove it, if a caller needs more).

## Key routes (agent-facing)

- `/merge-audio` — video+audio mux; `options.durationPolicy`: `trimAudio` (default), `freezeLastFrame`, `loopVideo`; `options.audioDelayMs`.
- `/mix-audio` — overlay/concat 2-10 audio tracks (per-track volume/offsetMs).
- `/concat-n` — URL-based N-video concat (normalize → concat demuxer). The older pairwise multipart `/concat` remains.
- `/collage`, `/video-to-gif`, `/extract-first-frame` (`timestampSec` optional), `/extract-last-frame`.
- `/transform-video`, `/transform-audio` — re-encode/downscale/trim; `start_sec` (input-side `-ss`) skips the head of the file and `max_duration` caps what follows; transform-audio also extracts audio from video (`-vn`). Skipping into a track is `start_sec` here — `audioDelayMs` on `/merge-audio` is the opposite (it inserts leading silence).
- `/render-model-preview` — still PNG of a GLB/glTF/OBJ/STL/PLY at a 3/4 angle with studio light (`og/model_render.py`: trimesh + numpy + Pillow, no GPU/browser); Ropewalk stores it as the 3D file's `previewUrl`.
- `/compose-og-card` templates: `generation`, `model`, `canvas`, `marketing` (+ `variant` montage/about/pricing/calm, `og/page_cards.py`), `media` (per result type, `og/media_cards.py`), `invite`.
- OG card icons are Lucide (the site's icon set): official SVGs from `lucide-static` at the front's pinned version (0.577.0) vendored in `og/assets/lucide/` with Lucide's ISC `LICENSE`, drawn by `og/lucide.py` (path/arc flattening, 2px-on-24 round stroke, supersampled). Add a new icon by copying its SVG from the same version.
- `/render-document` (`{ html, previewPages? }` → PDF, page count, cover and contact-sheet JPEGs, layout `problems`, `imagesFailed`), `/create-xlsx` (workbook spec → formulas, charts, dropdowns; format in `documents/sheets.py`), `/extract-images` (`{ url }` → pictures inside a PDF / DOCX / PPTX / XLSX). Code in `documents/`; every job runs in a child process (`documents/worker.py`, 90 s, `DOCUMENT_MEMORY_MB` default 1400) so a bad page cannot take a gunicorn worker down. WeasyPrint has no JavaScript.
- Document fonts: `documents/fonts` (OFL, all with Cyrillic, static weights made by `scripts/fetch_fonts.py`), linked into the system fonts by the Dockerfile. An emoji font must not be named in a font stack: it also draws the digits, so `render.py` strips it.
- All caller-supplied URLs go through `ssrf_guard.safe_get` — never bypass it.
