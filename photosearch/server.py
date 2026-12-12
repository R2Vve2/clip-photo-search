"""Local web UI: type what you're looking for, see matching photos; click one for similar photos.

    PHOTOS=~/Pictures uvicorn photosearch.server:create_app --factory --port 8070
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from .embedders import get_embedder
from .index import PhotoIndex

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>photo search</title>
<style>body{font-family:system-ui;margin:1.5rem;background:#111;color:#eee}
input{width:60%;padding:.7rem;font-size:1.05rem;border-radius:8px;border:0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin-top:1rem}
.grid figure{margin:0;cursor:pointer}.grid img{width:100%;height:180px;object-fit:cover;border-radius:6px}
figcaption{font-size:.75rem;color:#aaa;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
#status{color:#aaa;margin-top:.5rem}</style></head><body>
<h2>Search your photos</h2>
<input id="q" placeholder="e.g. sunset at the beach, a cat on a sofa, birthday cake" autofocus>
<div id="status"></div><div class="grid" id="grid"></div>
<script>
const grid = document.getElementById('grid'), status = document.getElementById('status');
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function show(items, label) {
  status.textContent = label;
  grid.innerHTML = items.map(r => `<figure data-p="${esc(r.path)}">
    <img loading="lazy" src="/image?path=${encodeURIComponent(r.path)}">
    <figcaption>${esc(r.path)} · ${r.score.toFixed(3)}</figcaption></figure>`).join('');
  grid.querySelectorAll('figure').forEach(f => f.onclick = () => similar(f.dataset.p));
}
async function search(q) {
  const r = await fetch('/search?q=' + encodeURIComponent(q)); show(await r.json(), 'Results for "' + q + '"');
}
async function similar(p) {
  const r = await fetch('/similar?path=' + encodeURIComponent(p)); show(await r.json(), 'Similar to ' + p);
}
document.getElementById('q').addEventListener('keydown', e => { if (e.key === 'Enter') search(e.target.value); });
</script></body></html>"""


def create_app(index: PhotoIndex | None = None) -> FastAPI:
    if index is None:
        index = PhotoIndex(os.environ.get("PHOTOS", "."), get_embedder(os.environ.get("PHOTOSEARCH_MODEL", "clip")))
        index.update()
    app = FastAPI(title="clip-photo-search")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return PAGE

    @app.get("/search")
    def search(q: str = Query(..., min_length=1, max_length=300), k: int = Query(24, ge=1, le=200)):
        return index.search_text(q, k)

    @app.get("/similar")
    def similar(path: str, k: int = Query(24, ge=1, le=200)):
        try:
            return index.search_image(index.resolve(path), k)
        except KeyError as e:
            raise HTTPException(404, "not in index") from e

    @app.get("/image")
    def image(path: str):
        try:
            return FileResponse(index.resolve(path))  # only files that are in the index can be served
        except KeyError as e:
            raise HTTPException(404, "not in index") from e

    @app.get("/duplicates")
    def duplicates(threshold: float = Query(0.95, ge=0.5, le=1.0),
                   max_pixel_diff: float = Query(0.03, ge=0.0, le=1.0)):
        return index.duplicates(threshold, None if max_pixel_diff >= 1 else max_pixel_diff)

    @app.post("/reindex")
    def reindex():
        return index.update()

    return app
