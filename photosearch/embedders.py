"""Image/text embedders that share one vector space.

CLIP was trained contrastively on 400M (image, caption) pairs: matching pairs are pulled
together and mismatched pairs pushed apart, so an image and a sentence describing it end
up with a high cosine similarity. That single property gives us text->image search,
image->image search and zero-shot tagging with no training of our own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

PROMPT_TEMPLATES = ["a photo of {}.", "a picture of {}.", "an image showing {}.", "a close-up photo of {}.",
                    "a blurry photo of {}.", "a photo of the {}."]


class Embedder(Protocol):
    name: str
    dim: int

    def embed_images(self, paths: list[Path]) -> np.ndarray: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _features(out):
    """transformers < 5 returns a tensor; transformers >= 5 returns an output object whose
    pooler_output holds the projected embedding."""
    return out if hasattr(out, "float") else out.pooler_output


def load_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    img.draft("RGB", (512, 512))  # fast JPEG decode at reduced size
    return img.convert("RGB")


MULTILINGUAL_TEXT = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


class ClipEmbedder:
    """`text_model` swaps in a different text encoder that was trained to land in the same space as
    this image encoder, e.g. MULTILINGUAL_TEXT (Arabic, French, German, ... 50+ languages), which was
    distilled from openai/clip-vit-base-patch32's text tower. Image embeddings, and therefore an
    existing index, are unchanged."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None,
                 batch_size: int = 32, text_model: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.dim = self.model.config.projection_dim
        self.name, self.batch_size = model_name, batch_size
        self.text_encoder = None
        if text_model:
            from sentence_transformers import SentenceTransformer

            self.text_encoder = SentenceTransformer(text_model, device=self.device)

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        out = []
        for i in range(0, len(paths), self.batch_size):
            imgs = [p if isinstance(p, Image.Image) else load_rgb(p) for p in paths[i:i + self.batch_size]]
            inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                feats = _features(self.model.get_image_features(**inputs))
            out.append(feats.float().cpu().numpy())
        return _normalize(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if self.text_encoder is not None:
            return _normalize(np.asarray(self.text_encoder.encode(texts), dtype=np.float32))
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with self.torch.no_grad():
            feats = _features(self.model.get_text_features(**inputs))
        return _normalize(feats.float().cpu().numpy())


COLORS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0), "white": (1, 1, 1),
          "black": (0, 0, 0), "purple": (0.5, 0, 0.5), "orange": (1, 0.5, 0)}


class ColorEmbedder:
    """Tiny offline stand-in for CLIP used by tests and CI: images map to their mean colour,
    texts map to the colour words they mention. Same API, same shared-space idea."""

    name, dim = "color-toy", 4

    @staticmethod
    def _vec(rgb) -> np.ndarray:
        r, g, b = rgb
        return np.array([r - 0.5, g - 0.5, b - 0.5, 0.15], dtype=np.float32)

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        vecs = [self._vec(np.asarray(load_rgb(p).resize((16, 16)), dtype=np.float32).mean((0, 1)) / 255)
                for p in paths]
        return _normalize(np.stack(vecs)) if vecs else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            hits = [COLORS[w] for w in t.lower().replace(".", " ").split() if w in COLORS]
            vecs.append(self._vec(np.mean(hits, axis=0)) if hits else np.array([0, 0, 0, 1.0], np.float32))
        return _normalize(np.stack(vecs))


def get_embedder(name: str = "clip") -> Embedder:
    if name == "toy":
        return ColorEmbedder()
    if name == "clip":
        return ClipEmbedder()
    if name == "clip-multilingual":  # same image space, text queries in 50+ languages incl. Arabic
        return ClipEmbedder(text_model=MULTILINGUAL_TEXT)
    return ClipEmbedder(name)
