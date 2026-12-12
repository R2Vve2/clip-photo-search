# clip-photo-search

[![CI](https://github.com/R2Vve2/clip-photo-search/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/clip-photo-search/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![CLIP](https://img.shields.io/badge/model-CLIP-412991) ![License](https://img.shields.io/badge/license-MIT-green)

**Search your own photo folders by describing what is in them: "sunset at the beach", "receipt", "my cat on the sofa". Runs 100% locally, so your photos never leave your machine.** Also finds similar photos, groups near-duplicates (bursts, WhatsApp re-saves), and auto-tags photos with labels you choose, with zero training.

```bash
pip install -e ".[clip]"
photosearch search ~/Pictures "birthday cake with candles"
photosearch similar ~/Pictures ~/Pictures/2025/IMG_1234.jpg
photosearch dupes ~/Pictures                       # true copies only (pixel-checked)
photosearch --model clip-multilingual search ~/Pictures "غروب الشمس على البحر"   # Arabic and 50+ languages
photosearch tag ~/Pictures --labels "beach,food,document,pet,people,city" --out tags.json
PHOTOS=~/Pictures uvicorn photosearch.server:create_app --factory --port 8070     # web UI
```

## How it works

CLIP was trained on 400 million image-caption pairs with a **contrastive** objective: the embedding of an image and the embedding of its caption are pulled together, mismatched pairs pushed apart. After training, images and text live in the same vector space, so:

- **text → image search** = embed the query, rank photos by cosine similarity;
- **image → image search** = rank photos by similarity to a photo;
- **zero-shot tagging** = embed each label with several prompt templates ("a photo of {}", "a close-up photo of {}", ...; *prompt ensembling*), then softmax over labels per photo;
- **duplicate detection** = photo pairs above a similarity threshold **that also match pixel by pixel**, grouped with union-find (see below for why CLIP alone is not enough).

```mermaid
flowchart LR
  F[photo folder] --> S[scan: new / changed / deleted files] --> E[CLIP image encoder] --> V[(embeddings.npy + meta.json)]
  Q["query text"] --> T[CLIP text encoder] --> C{cosine similarity}
  V --> C --> R[ranked photos]
```

## Benchmark

`python benchmarks/zero_shot_cifar10.py --n 2000` measures the exact model this tool uses on CIFAR-10 test images it was never trained on:

| Measurement (openai/clip-vit-base-patch32, 2,000 random CIFAR-10 test images, CPU) | Result |
|---|---|
| Zero-shot accuracy, single prompt "a photo of a {class}." | 88.2% |
| Zero-shot accuracy, 6-template prompt ensemble (what `tag` uses) | **88.9%** |
| Text → image precision@10 (are the top 10 results all the right class?) | **100%** |
| Embedding speed on a laptop CPU (while another training job was running) | 12 images/s |

And an end-to-end run of the actual app on a folder of 300 of those images (real output):

```text
index: 300 photos indexed in 66.6 s; re-index of the unchanged folder: 0.11 s
'a ship on the sea'       -> ship, ship, ship, ship, ship
'a cute kitten'           -> cat, cat, cat, cat, cat
'a red car'               -> automobile x5
'an animal with antlers'  -> deer x5        (no class is called "antlers")
'a plane in the sky'      -> airplane, airplane, airplane, bird, airplane
```

24 of the 25 top results are correct, with no training on these images. Indexing uses the GPU automatically when one is available.

## Searching in Arabic (and 50+ other languages)

OpenAI's CLIP text encoder was trained on English captions; Arabic queries come out as noise. `--model clip-multilingual` swaps in `sentence-transformers/clip-ViT-B-32-multilingual-v1`, a multilingual text encoder distilled into **the same vector space as the image encoder this tool already uses**, so existing indexes keep working and no photo is re-embedded.

Same 35 wallpapers, each query asked in English and in Arabic; does the Arabic query's top result match the English one's?

| Query (English / Arabic) | `clip` | `clip-multilingual` |
|---|---|---|
| a mountain lake / بحيرة وجبال | same | same |
| abstract colorful shapes / أشكال ملونة مجردة | a lake | another abstract image |
| a desert with sand dunes / صحراء وكثبان رملية | different | same |
| a flower / وردة | a plain blue image | same |
| sunset over water / غروب الشمس على المية (Egyptian dialect) | different | same |
| **Arabic top result agrees with English** | **1/5** | **4/5** (the 5th is also correct) |

English results are unchanged. Cost: a second ~540 MB model download and a slower first query. Not covered by CI (it needs the download); measured by hand as above.

## Duplicates: why CLIP similarity alone is not enough

Run on 34 Windows wallpapers plus one WhatsApp-style copy (resized to 800 px, JPEG quality 70), the first version grouped 10 "duplicate" sets at threshold 0.95, most of them **different images**: dark and light versions of one design, colour variants of another. CLIP measures content, not pixels:

| Pair | CLIP similarity | Pixel difference (32x32 thumbnails) |
|---|---|---|
| identical files under two names | 1.000 | 0.000 |
| photo vs. its resized, re-compressed copy | **0.964** | **0.001** |
| two colour variants of one design | **0.992** | 0.077 |
| dark vs. light version of one wallpaper | 0.983 | 0.230 |

No CLIP threshold separates the copy from the variants, but the pixel check does, with a wide margin. `dupes` now requires both (default `--max-pixel-diff 0.03`) and finds exactly the 3 real copy pairs. To group burst shots and edits as well, use `--max-pixel-diff 1` (content only).

## Practical details

- **Incremental indexing**: files are keyed by path + size + modification time; re-indexing a 20k-photo library only embeds the new or edited photos. Deleted photos are dropped.
- **Everything in one folder**: `<photos>/.photosearch/embeddings.npy` + `meta.json`. No database server. An index built with a different model is ignored, never mixed.
- **Robust**: corrupt or unreadable files are skipped and reported, not fatal. Fast JPEG decode via draft mode.
- **Safe web UI**: the server only serves files that are in the index; `../` paths and other files return 404.
- **Server**: `PHOTOSEARCH_MODEL=clip-multilingual` enables Arabic queries in the web UI.
- **GPU optional**: runs on CPU; uses CUDA automatically when available. Any Hugging Face CLIP checkpoint works (`--model openai/clip-vit-large-patch14` for higher accuracy).

## Tests

`pytest -q`: 8 tests using a tiny colour-based stand-in embedder with the same interface as CLIP (so CI needs no 600 MB download): text search finds the right colours, image search excludes the query itself, near-duplicates are grouped while a same-content, different-pixels variant is not, re-indexing is incremental (only the edited photo is re-embedded, deleted photos are removed), indexes from another model are ignored, zero-shot tags, CLI, web API and path-traversal protection. The real CLIP path is exercised by the benchmark script.

## License

MIT. CLIP weights are downloaded from Hugging Face under OpenAI's license.
