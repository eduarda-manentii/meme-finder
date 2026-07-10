"""Modo 2: print da conversa -> intenção do meme -> query de busca.

Usa um VLM local via Ollama (gratuito). O VLM lê o print, entende o
contexto e devolve uma frase curta em inglês descrevendo o meme ideal
(inglês porque a descrição visual conversa melhor com o espaço CLIP;
a busca por texto livre do usuário continua funcionando em pt-br).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llava"  # alternativas: qwen2.5vl, llama3.2-vision

PROMPT = """You are helping pick the perfect reaction meme for a chat conversation.
Look at this chat screenshot. Identify: what was said, the tone, and what
kind of reaction/meme would be the funniest reply.

Respond with ONLY a short visual description (max 15 words, in English) of
the ideal meme image to reply with. Describe the SCENE/EMOTION, not the joke.
Example: "epic movie hero charging into battle alone, dramatic sacrifice"
"""


def screenshot_to_query(image_path: Path, model: str = DEFAULT_MODEL) -> str:
    """Interpreta o print e devolve a query de busca gerada pelo VLM."""
    image_b64 = base64.b64encode(image_path.read_bytes()).decode()
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "user", "content": PROMPT, "images": [image_b64]}
            ],
        }
    ).encode()

    request = Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urlopen(request, timeout=300) as response:
            body = json.load(response)
    except OSError as exc:
        raise RuntimeError(
            "Não consegui falar com o Ollama em localhost:11434. "
            "Ele está rodando? (instale em https://ollama.com e rode "
            f"`ollama pull {model}`)"
        ) from exc

    return body["message"]["content"].strip().strip('"')
