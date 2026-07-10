"""Embeddings multimodais: imagens via CLIP, texto via encoder multilíngue alinhado.

Par de modelos do sentence-transformers que compartilham o mesmo espaço vetorial:
  - clip-ViT-B-32                  -> encoda IMAGENS
  - clip-ViT-B-32-multilingual-v1  -> encoda TEXTO (pt-br incluso)

Isso permite indexar imagens e buscar em português.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from PIL import Image

IMAGE_MODEL = "clip-ViT-B-32"
TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


class EmbeddingService:
    """Carrega os modelos de forma lazy (o download só acontece no 1º uso)."""

    @cached_property
    def _image_model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(IMAGE_MODEL)

    @cached_property
    def _text_model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(TEXT_MODEL)

    def embed_image(self, path: Path) -> list[float]:
        with Image.open(path) as img:
            vector = self._image_model.encode(img.convert("RGB"))
        return vector.tolist()

    def embed_text(self, query: str) -> list[float]:
        return self._text_model.encode(query).tolist()
