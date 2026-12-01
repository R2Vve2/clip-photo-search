"""Measure the real CLIP model used by photosearch on CIFAR-10 (10,000 test images, 10 classes).

    python benchmarks/zero_shot_cifar10.py --n 2000

Reports (1) zero-shot classification accuracy with and without prompt ensembling and
(2) text->image retrieval precision@10 (query "a photo of a {class}", are the top 10 images
of that class?). No CIFAR training data is used: this is pure zero-shot transfer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from photosearch.embedders import PROMPT_TEMPLATES, ClipEmbedder  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


PARQUET_URL = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet"


def load_cifar10_test(data_dir: Path):
    """CIFAR-10 test split from the Hugging Face mirror (one 24 MB parquet file)."""
    import io

    import httpx
    import pyarrow.parquet as pq
    from PIL import Image

    path = data_dir / "cifar10_test.parquet"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", PARQUET_URL, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with path.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    table = pq.read_table(path).to_pydict()
    images = [Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in table["img"]]
    return images, np.array(table["label"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    a = ap.parse_args()
    all_images, all_labels = load_cifar10_test(Path(__file__).parent / "data")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(all_images), a.n, replace=False)
    images = [all_images[i] for i in idx]
    labels = all_labels[idx]
    emb = ClipEmbedder(a.model)
    t0 = time.time()
    X = emb.embed_images(images)
    secs = time.time() - t0

    single = emb.embed_texts([f"a photo of a {c}." for c in CLASSES])
    ens = []
    for c in CLASSES:
        v = emb.embed_texts([t.format(c) for t in PROMPT_TEMPLATES]).mean(0)
        ens.append(v / np.linalg.norm(v))
    ens = np.stack(ens)
    acc_single = float(((X @ single.T).argmax(1) == labels).mean())
    acc_ens = float(((X @ ens.T).argmax(1) == labels).mean())
    p_at_10 = float(np.mean([(labels[np.argsort(-(X @ single[c]))[:10]] == c).mean() for c in range(10)]))
    res = {"model": a.model, "images": a.n, "zero_shot_acc_single_prompt": acc_single,
           "zero_shot_acc_prompt_ensemble": acc_ens, "text_to_image_precision_at_10": p_at_10,
           "images_per_second": round(a.n / secs, 1), "device": emb.device}
    print(json.dumps(res, indent=2))
    (Path(__file__).parent / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
