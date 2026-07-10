"""Indexação: varre a pasta de memes e grava embeddings no repositório."""

from __future__ import annotations

from pathlib import Path

from .embeddings import EmbeddingService
from .store import MemeRepository

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def index_folder(
    folder: Path,
    repo: MemeRepository,
    embedder: EmbeddingService,
    *,
    force: bool = False,
) -> tuple[int, int]:
    """Indexa imagens novas. Retorna (indexados, pulados)."""
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Pasta não encontrada: {folder}. Crie-a ou aponte para a pasta certa."
        )
    indexed = skipped = 0
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        if not force and repo.is_indexed(path):
            skipped += 1
            continue
        try:
            repo.upsert(path, embedder.embed_image(path))
            indexed += 1
            print(f"  [ok] {path.name}")
        except Exception as exc:  # imagem corrompida não derruba o batch
            print(f"  [erro] {path.name}: {exc}")
    return indexed, skipped
