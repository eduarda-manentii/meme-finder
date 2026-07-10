"""Seed: popula o acervo com os templates populares do Imgflip.

API pública, sem chave: https://api.imgflip.com/get_memes
Retorna ~100 templates com nome + url da imagem.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

from .embeddings import EmbeddingService
from .store import MemeRepository

IMGFLIP_API = "https://api.imgflip.com/get_memes"
USER_AGENT = "meme-finder/0.1 (personal project)"


def _sanitize(name: str) -> str:
    """'One Does Not Simply' -> 'One-Does-Not-Simply'."""
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")


def fetch_templates() -> list[dict]:
    request = Request(IMGFLIP_API, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        body = json.load(response)
    if not body.get("success"):
        raise RuntimeError(f"Imgflip respondeu erro: {body}")
    return body["data"]["memes"]


def _download(url: str, dest: Path) -> None:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        dest.write_bytes(response.read())


def seed_from_imgflip(
    dest_folder: Path,
    repo: MemeRepository,
    embedder: EmbeddingService,
) -> int:
    """Baixa e indexa os templates. Idempotente. Retorna nº de indexados."""
    dest_folder.mkdir(parents=True, exist_ok=True)
    templates = fetch_templates()
    print(f"Imgflip retornou {len(templates)} templates.\n")

    indexed = 0
    for meme in templates:
        name = meme["name"]
        suffix = Path(meme["url"]).suffix or ".jpg"
        path = dest_folder / f"{_sanitize(name)}{suffix}"

        if repo.is_indexed(path):
            continue
        try:
            if not path.exists():
                _download(meme["url"], path)
            # Dois vetores -> mesma imagem: o visual e o nome do template.
            repo.upsert(path, embedder.embed_image(path))
            repo.upsert(path, embedder.embed_text(name), id_suffix="::name")
            indexed += 1
            print(f"  [ok] {name}")
        except Exception as exc:
            print(f"  [erro] {name}: {exc}")
    return indexed
