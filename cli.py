"""CLI do meme-finder.

Uso:
  python cli.py index ~/memes                 # indexa sua pasta de memes
  python cli.py search "aragorn for frodo"    # modo 1: descrever o meme
  python cli.py print conversa.png            # modo 2: print -> meme ideal
"""

from __future__ import annotations

import argparse
from pathlib import Path

from meme_finder.embeddings import EmbeddingService
from meme_finder.indexer import index_folder
from meme_finder.store import MemeRepository

DB_PATH = Path(__file__).parent / ".chroma"


def _print_results(results) -> None:
    if not results:
        print("Nenhum resultado. Já rodou `index`?")
        return
    for i, r in enumerate(results, 1):
        print(f"{i:>2}. [{r.score:.2f}] {r.path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="meme-finder")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Indexa uma pasta de memes")
    p_index.add_argument("folder", type=Path)
    p_index.add_argument("--force", action="store_true", help="Reindexa tudo")

    p_search = sub.add_parser("search", help="Busca por descrição (pt-br ok)")
    p_search.add_argument("query")
    p_search.add_argument("--top", type=int, default=10)

    p_print = sub.add_parser("print", help="Print da conversa -> meme ideal")
    p_print.add_argument("image", type=Path)
    p_print.add_argument("--top", type=int, default=10)
    p_print.add_argument("--model", default="llava", help="Modelo VLM no Ollama")

    p_seed = sub.add_parser("seed", help="Baixa e indexa templates do Imgflip")
    p_seed.add_argument(
        "--dest", type=Path, default=Path.home() / "meus-memes" / "imgflip"
    )

    args = parser.parse_args()
    repo = MemeRepository(DB_PATH)
    embedder = EmbeddingService()

    if args.command == "index":
        indexed, skipped = index_folder(args.folder, repo, embedder, force=args.force)
        print(f"\n{indexed} indexados, {skipped} já existiam. Total: {repo.count()}")

    elif args.command == "seed":
        from meme_finder.seed import seed_from_imgflip

        indexed = seed_from_imgflip(args.dest, repo, embedder)
        print(f"\n{indexed} templates novos indexados em {args.dest}")

    elif args.command == "search":
        _print_results(repo.search(embedder.embed_text(args.query), args.top))

    elif args.command == "print":
        from meme_finder.screenshot import screenshot_to_query

        query = screenshot_to_query(args.image, model=args.model)
        print(f'VLM interpretou o print como: "{query}"\n')
        _print_results(repo.search(embedder.embed_text(query), args.top))


if __name__ == "__main__":
    main()
