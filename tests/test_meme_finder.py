"""Testes de contrato — nenhum modelo/rede real é carregado (tudo mockado).

Rodar: pip install pytest && pytest tests/ -v
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from meme_finder.indexer import index_folder
from meme_finder.store import SearchResult


class FakeRepo:
    def __init__(self, already_indexed: set[str] | None = None) -> None:
        self.upserts: list[str] = []
        self._indexed = already_indexed or set()

    def is_indexed(self, path: Path) -> bool:
        return path.name in self._indexed

    def upsert(self, path: Path, embedding: list[float]) -> None:
        self.upserts.append(path.name)


class FakeEmbedder:
    def embed_image(self, path: Path) -> list[float]:
        return [0.1, 0.2]


def test_indexer_pula_arquivos_ja_indexados(tmp_path: Path) -> None:
    (tmp_path / "novo.png").write_bytes(b"x")
    (tmp_path / "velho.png").write_bytes(b"x")
    (tmp_path / "ignorar.txt").write_text("nao é imagem")

    repo = FakeRepo(already_indexed={"velho.png"})
    indexed, skipped = index_folder(tmp_path, repo, FakeEmbedder())

    assert indexed == 1
    assert skipped == 1
    assert repo.upserts == ["novo.png"]


def test_indexer_nao_derruba_batch_com_imagem_corrompida(tmp_path: Path) -> None:
    (tmp_path / "quebrada.png").write_bytes(b"x")
    (tmp_path / "boa.png").write_bytes(b"x")

    embedder = MagicMock()
    embedder.embed_image.side_effect = [ValueError("corrompida"), [0.1]]

    repo = FakeRepo()
    indexed, _ = index_folder(tmp_path, repo, embedder)

    assert indexed == 1  # a boa entrou apesar do erro na primeira


def test_screenshot_to_query_extrai_resposta_do_ollama(tmp_path: Path) -> None:
    from meme_finder.screenshot import screenshot_to_query

    img = tmp_path / "print.png"
    img.write_bytes(b"fake-image")

    fake_body = json.dumps(
        {"message": {"content": ' "epic hero charging into battle" '}}
    ).encode()
    fake_response = MagicMock()
    fake_response.__enter__.return_value.read.return_value = fake_body
    # json.load lê via .read(); simplificamos mockando urlopen inteiro:
    with patch("meme_finder.screenshot.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = MagicMock(
            read=MagicMock(return_value=fake_body)
        )
        query = screenshot_to_query(img)

    assert query == "epic hero charging into battle"


def test_screenshot_to_query_erro_amigavel_sem_ollama(tmp_path: Path) -> None:
    from meme_finder.screenshot import screenshot_to_query

    img = tmp_path / "print.png"
    img.write_bytes(b"fake-image")

    with patch("meme_finder.screenshot.urlopen", side_effect=OSError("refused")):
        with pytest.raises(RuntimeError, match="Ollama"):
            screenshot_to_query(img)


def test_search_result_ordena_por_score() -> None:
    results = [SearchResult("a.png", 0.9), SearchResult("b.png", 0.4)]
    assert results[0].score > results[1].score


def test_sanitize_nome_de_template() -> None:
    from meme_finder.seed import _sanitize

    assert _sanitize("One Does Not Simply") == "One-Does-Not-Simply"
    assert _sanitize("Y U No!?") == "Y-U-No"


def test_indexer_falha_alto_com_pasta_inexistente(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Pasta não encontrada"):
        index_folder(tmp_path / "nao-existe", FakeRepo(), FakeEmbedder())


def test_seed_indexa_visual_e_nome_e_pula_ja_indexados(tmp_path: Path) -> None:
    from meme_finder import seed

    templates = [
        {"name": "Distracted Boyfriend", "url": "http://x/db.jpg"},
        {"name": "Ja Indexado", "url": "http://x/ji.jpg"},
    ]
    repo = MagicMock()
    repo.is_indexed.side_effect = lambda p: "Ja-Indexado" in str(p)

    with patch.object(seed, "fetch_templates", return_value=templates), patch.object(
        seed, "_download", lambda url, dest: dest.write_bytes(b"img")
    ):
        indexed = seed.seed_from_imgflip(tmp_path, repo, FakeEmbedderComTexto())

    assert indexed == 1
    assert repo.upsert.call_count == 2  # visual + nome, só do novo
    _, kwargs = repo.upsert.call_args
    assert kwargs.get("id_suffix") == "::name"


class FakeEmbedderComTexto(FakeEmbedder):
    def embed_text(self, text: str) -> list[float]:
        return [0.3, 0.4]


# ---- testes da API web (fastapi TestClient, repo/embedder fakes) ----

class FakeSearchRepo:
    def __init__(self, results):
        self._results = results
        self.indexed_paths: set[str] = set()

    def search(self, embedding, top_k=10):
        return self._results[:top_k]

    def is_indexed(self, path) -> bool:
        return str(path) in self.indexed_paths


def _make_client(repo):
    from fastapi.testclient import TestClient
    from app import create_app

    class NoopEmbedder:
        def embed_text(self, q): return [0.1]

    return TestClient(create_app(repo, NoopEmbedder()))


def test_api_search_retorna_resultados() -> None:
    repo = FakeSearchRepo([SearchResult("/x/a.png", 0.91)])
    client = _make_client(repo)
    body = client.post("/api/search", json={"query": "for frodo"}).json()
    assert body["results"] == [{"path": "/x/a.png", "score": 0.91}]


def test_media_bloqueia_arquivo_fora_do_indice(tmp_path: Path) -> None:
    secreto = tmp_path / "senhas.png"
    secreto.write_bytes(b"x")
    client = _make_client(FakeSearchRepo([]))  # nada indexado
    resp = client.get("/media", params={"path": str(secreto)})
    assert resp.status_code == 404  # path traversal barrado


def test_media_serve_arquivo_indexado(tmp_path: Path) -> None:
    meme = tmp_path / "meme.png"
    meme.write_bytes(b"png-fake")
    repo = FakeSearchRepo([])
    repo.indexed_paths.add(str(meme.resolve()))
    client = _make_client(repo)
    resp = client.get("/media", params={"path": str(meme)})
    assert resp.status_code == 200


def test_api_print_erro_503_sem_ollama(tmp_path: Path) -> None:
    client = _make_client(FakeSearchRepo([]))
    with patch("meme_finder.screenshot.screenshot_to_query",
               side_effect=RuntimeError("Ollama fora do ar")):
        resp = client.post("/api/print", files={"file": ("p.png", b"img", "image/png")})
    assert resp.status_code == 503
    assert "Ollama" in resp.json()["detail"]


def test_search_em_indice_vazio_retorna_vazio(tmp_path: Path) -> None:
    chromadb = pytest.importorskip("chromadb")  # exige chromadb real
    from meme_finder.store import MemeRepository

    repo = MemeRepository(tmp_path / "chroma-vazio")
    assert repo.search([0.1, 0.2], top_k=5) == []
