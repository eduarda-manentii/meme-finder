"""UI web local: arrasta o print de um lado, o meme aparece do outro.

Rodar:  python app.py   (abre em http://localhost:8420)

Reaproveita os mesmos módulos do CLI — nada de lógica duplicada.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from meme_finder.embeddings import EmbeddingService
from meme_finder.store import MemeRepository

DB_PATH = Path(__file__).parent / ".chroma"
INDEX_HTML = Path(__file__).parent / "static" / "index.html"


class SearchBody(BaseModel):
    query: str
    top: int = 12


def create_app(repo: MemeRepository, embedder: EmbeddingService) -> FastAPI:
    app = FastAPI(title="meme-finder")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return INDEX_HTML.read_text(encoding="utf-8")

    @app.post("/api/search")
    def search(body: SearchBody) -> dict:
        results = repo.search(embedder.embed_text(body.query), body.top)
        return {"query": body.query, "results": [vars(r) for r in results]}

    @app.post("/api/print")
    async def from_print(file: UploadFile) -> dict:
        from meme_finder.screenshot import screenshot_to_query

        suffix = Path(file.filename or "print.png").suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        try:
            query = screenshot_to_query(tmp_path)
        except RuntimeError as exc:  # Ollama fora do ar -> erro acionável
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        results = repo.search(embedder.embed_text(query), 12)
        return {"query": query, "results": [vars(r) for r in results]}

    @app.get("/media")
    def media(path: str) -> FileResponse:
        resolved = Path(path).resolve()
        # Autorização: só serve arquivos que estão no índice (bloqueia
        # path traversal — /media não é um leitor de disco arbitrário).
        if not repo.is_indexed(resolved) or not resolved.is_file():
            raise HTTPException(status_code=404, detail="Não indexado.")
        return FileResponse(resolved)

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        create_app(MemeRepository(DB_PATH), EmbeddingService()),
        host="127.0.0.1",
        port=8420,
    )
