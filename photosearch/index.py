"""An incremental, on-disk index of a photo folder.

Only new or modified files are embedded on re-index (keyed by path + size + mtime), so
indexing 20k photos once and then a few new ones each day stays cheap. Everything lives in
`<folder>/.photosearch/`: embeddings.npy + meta.json. No database server needed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .embedders import PROMPT_TEMPLATES, Embedder, load_rgb

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


class PhotoIndex:
    def __init__(self, root: str | Path, embedder: Embedder, store: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        self.embedder = embedder
        self.store = Path(store) if store else self.root / ".photosearch"
        self.paths: list[str] = []      # relative POSIX paths
        self.stamps: list[str] = []     # "size:mtime" to detect changes
        self.vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        meta, emb = self.store / "meta.json", self.store / "embeddings.npy"
        if meta.exists() and emb.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            if m.get("model") == self.embedder.name:  # embeddings from another model are useless
                self.paths, self.stamps = m["paths"], m["stamps"]
                self.vectors = np.load(emb)

    def save(self) -> None:
        self.store.mkdir(parents=True, exist_ok=True)
        np.save(self.store / "embeddings.npy", self.vectors)
        (self.store / "meta.json").write_text(json.dumps(
            {"model": self.embedder.name, "paths": self.paths, "stamps": self.stamps}), encoding="utf-8")

    # ------------------------------------------------------------------ indexing
    def scan(self) -> dict[str, str]:
        found = {}
        for p in self.root.rglob("*"):
            if p.suffix.lower() in IMAGE_EXT and p.is_file() and ".photosearch" not in p.parts:
                st = p.stat()
                found[p.relative_to(self.root).as_posix()] = f"{st.st_size}:{int(st.st_mtime)}"
        return found

    def update(self, batch: int = 64, progress=None) -> dict:
        t0 = time.time()
        found = self.scan()
        current = dict(zip(self.paths, self.stamps, strict=True))
        keep = [i for i, p in enumerate(self.paths) if found.get(p) == self.stamps[i]]
        todo = [p for p, s in found.items() if current.get(p) != s]
        removed = sum(1 for p in current if p not in found)
        self.paths = [self.paths[i] for i in keep]
        self.stamps = [self.stamps[i] for i in keep]
        self.vectors = self.vectors[keep]
        failed = []
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            ok = []
            for rel in chunk:  # skip corrupt / unreadable files instead of aborting the run
                try:
                    vec = self.embedder.embed_images([self.root / rel])
                    ok.append((rel, vec[0]))
                except Exception:  # noqa: BLE001
                    failed.append(rel)
            if ok:
                self.paths += [r for r, _ in ok]
                self.stamps += [found[r] for r, _ in ok]
                self.vectors = np.concatenate([self.vectors, np.stack([v for _, v in ok])])
            if progress:
                progress(min(i + batch, len(todo)), len(todo))
        self.save()
        return {"indexed": len(self.paths), "added_or_changed": len(todo) - len(failed),
                "removed": removed, "failed": failed, "seconds": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ queries
    def _top(self, q: np.ndarray, k: int, exclude: int | None = None) -> list[dict]:
        if not self.paths:
            return []
        sims = self.vectors @ q
        if exclude is not None:
            sims[exclude] = -np.inf
        top = np.argsort(-sims)[:k]
        return [{"path": self.paths[i], "score": round(float(sims[i]), 4)} for i in top if np.isfinite(sims[i])]

    def search_text(self, query: str, k: int = 12) -> list[dict]:
        return self._top(self.embedder.embed_texts([query])[0], k)

    def search_image(self, image: str | Path, k: int = 12) -> list[dict]:
        p = Path(image)
        rel = None
        try:
            rel = p.resolve().relative_to(self.root).as_posix()
        except ValueError:
            pass
        if rel in self.paths:
            i = self.paths.index(rel)
            return self._top(self.vectors[i], k, exclude=i)
        return self._top(self.embedder.embed_images([p])[0], k)

    def _thumb(self, rel: str, cache: dict) -> np.ndarray | None:
        if rel not in cache:
            try:
                img = load_rgb(self.root / rel).resize((32, 32), Image.BILINEAR)
                cache[rel] = np.asarray(img, dtype=np.float32) / 255.0
            except Exception:  # noqa: BLE001 - deleted or unreadable since indexing
                cache[rel] = None
        return cache[rel]

    def duplicates(self, threshold: float = 0.95, max_pixel_diff: float | None = 0.03) -> list[list[str]]:
        """Group copies of the same photo (resized, re-compressed, WhatsApp re-saves) with union-find.

        CLIP similarity alone measures *content*: two colour variants of one design, or a dark and
        a light version of a wallpaper, can score higher (0.98+) than a real re-saved copy (0.96).
        So a candidate pair must also look the same pixel by pixel: the mean absolute difference of
        32x32 thumbnails must be <= max_pixel_diff (copies measure ~0.001, variants 0.06+).
        Pass max_pixel_diff=None to group by content only (bursts, edits, variants)."""
        n = len(self.paths)
        parent = list(range(n))
        thumbs: dict[str, np.ndarray | None] = {}

        def same_pixels(i: int, j: int) -> bool:
            if max_pixel_diff is None:
                return True
            a, b = self._thumb(self.paths[i], thumbs), self._thumb(self.paths[j], thumbs)
            return a is not None and b is not None and float(np.abs(a - b).mean()) <= max_pixel_diff

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for start in range(0, n, 1024):  # blockwise similarity keeps memory bounded
            sims = self.vectors[start:start + 1024] @ self.vectors.T
            for a, b in zip(*np.where(sims >= threshold), strict=True):
                i = start + int(a)
                if i < b and same_pixels(i, int(b)):
                    parent[find(i)] = find(int(b))
        groups: dict[int, list[str]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(self.paths[i])
        return sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)

    def tag(self, labels: list[str], top: int = 3, min_prob: float = 0.15, temperature: float = 100.0) -> dict:
        """Zero-shot tagging: each label is embedded with several prompt templates (prompt
        ensembling, +a few points of accuracy) and images get a softmax over labels."""
        label_vecs = []
        for lab in labels:
            v = self.embedder.embed_texts([t.format(lab) for t in PROMPT_TEMPLATES]).mean(0)
            label_vecs.append(v / np.linalg.norm(v))
        L = np.stack(label_vecs)
        logits = temperature * self.vectors @ L.T
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        out = {}
        for i, p in enumerate(self.paths):
            order = np.argsort(-probs[i])[:top]
            out[p] = [(labels[j], round(float(probs[i, j]), 3)) for j in order if probs[i, j] >= min_prob]
        return out

    def resolve(self, rel: str) -> Path:
        """Map an indexed relative path back to a file; refuses anything not in the index."""
        if rel not in self.paths:
            raise KeyError(rel)
        return self.root / rel
