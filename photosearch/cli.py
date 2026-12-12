"""photosearch index|search|similar|dupes|tag <folder> ..."""

from __future__ import annotations

import argparse
import json

from .embedders import get_embedder
from .index import PhotoIndex


def main(argv=None):
    p = argparse.ArgumentParser(prog="photosearch", description="Semantic search over your photo folders with CLIP")
    p.add_argument("--model", default="clip",
                   help="'clip' (default, English queries), 'clip-multilingual' (Arabic and 50+ languages, "
                        "same index), a HF CLIP model id, or 'toy'")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("index", "search", "similar", "dupes", "tag"):
        s = sub.add_parser(name)
        s.add_argument("folder")
        if name == "search":
            s.add_argument("query")
        if name == "similar":
            s.add_argument("image")
        if name in ("search", "similar"):
            s.add_argument("-k", type=int, default=10)
        if name == "dupes":
            s.add_argument("--threshold", type=float, default=0.95)
            s.add_argument("--max-pixel-diff", type=float, default=0.03,
                           help="pixel check for true copies; pass 1 to group by content only (bursts, variants)")
        if name == "tag":
            s.add_argument("--labels", required=True, help="comma-separated, e.g. 'beach,food,dog,document'")
            s.add_argument("--out", default=None)
    a = p.parse_args(argv)

    idx = PhotoIndex(a.folder, get_embedder(a.model))
    stats = idx.update(progress=lambda d, n: print(f"\rembedding {d}/{n}", end="", flush=True))
    print(f"\rindex: {stats['indexed']} photos ({stats['added_or_changed']} new/changed, "
          f"{stats['removed']} removed) in {stats['seconds']}s")
    if a.cmd == "search":
        for r in idx.search_text(a.query, a.k):
            print(f"{r['score']:.3f}  {r['path']}")
    elif a.cmd == "similar":
        for r in idx.search_image(a.image, a.k):
            print(f"{r['score']:.3f}  {r['path']}")
    elif a.cmd == "dupes":
        for g in idx.duplicates(a.threshold, None if a.max_pixel_diff >= 1 else a.max_pixel_diff):
            print(" == ".join(g))
    elif a.cmd == "tag":
        tags = idx.tag([t.strip() for t in a.labels.split(",") if t.strip()])
        for path, ts in tags.items():
            print(f"{path}: {', '.join(f'{lab} ({pr:.0%})' for lab, pr in ts)}")
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(tags, f, indent=2)


if __name__ == "__main__":
    main()
