"""Persistência e busca vetorial (ChromaDB local, zero infra)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

COLLECTION = "memes"


@dataclass(frozen=True)
class SearchResult:
    path: str
    score: float  # similaridade (1 - distância cosseno), maior = melhor


class MemeRepository:
    def __init__(self, db_path: Path) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=str(db_path))
        self._collection = client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self, meme_path: Path, embedding: list[float], *, id_suffix: str = ""
    ) -> None:
        """Um mesmo arquivo pode ter vários vetores (visual, nome do template...);
        o id_suffix diferencia as entradas, mas todas apontam pro mesmo path."""
        self._collection.upsert(
            ids=[str(meme_path.resolve()) + id_suffix],
            embeddings=[embedding],
            metadatas=[{"path": str(meme_path.resolve())}],
        )

    def is_indexed(self, meme_path: Path) -> bool:
        found = self._collection.get(ids=[str(meme_path.resolve())])
        return bool(found["ids"])

    def search(self, embedding: list[float], top_k: int = 10) -> list[SearchResult]:
        # Coleção vazia -> retorna vazio sem tocar no HNSW (o Chroma explode
        # com InternalError se consultar um índice sem segmentos no disco).
        total = self.count()
        if total == 0:
            return []
        # Pede 2x porque cada imagem pode ter até 2 vetores (visual + nome);
        # depois deduplica por path mantendo o melhor score.
        res = self._collection.query(
            query_embeddings=[embedding], n_results=min(top_k * 2, total)
        )
        if not res["ids"] or not res["ids"][0]:
            return []
        best: dict[str, float] = {}
        for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
            score = round(1 - dist, 4)
            path = meta["path"]
            if score > best.get(path, -1.0):
                best[path] = score
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        return [SearchResult(path=p, score=s) for p, s in ranked[:top_k]]

    def count(self) -> int:
        return self._collection.count()
