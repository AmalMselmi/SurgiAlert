"""Small client for the local Ollama server. Nothing leaves your computer."""
from __future__ import annotations

import httpx

from rag import config


class OllamaError(RuntimeError):
    """Ollama is not running, a model is missing, or the answer is unusable."""


class Ollama:
    def __init__(self, base_url: str = config.OLLAMA_URL, embed_model: str = config.EMBED_MODEL,
                 llm_model: str = config.LLM_MODEL, client: httpx.Client | None = None):
        self.embed_model = embed_model
        self.llm_model = llm_model
        # trust_env=False: never send local requests through a system proxy.
        self.client = client or httpx.Client(base_url=base_url, timeout=300, trust_env=False)

    def _post(self, path: str, body: dict) -> dict:
        try:
            response = self.client.post(path, json=body)
            response.raise_for_status()
            return response.json()
        except httpx.ConnectError as error:
            raise OllamaError("Cannot reach Ollama. Start the Ollama application.") from error
        except httpx.HTTPStatusError as error:
            raise OllamaError(
                f"Ollama error {error.response.status_code}: {error.response.text[:200]} "
                f"(is the model '{body['model']}' pulled?)") from error
        except (httpx.HTTPError, ValueError) as error:
            raise OllamaError(f"Ollama request failed: {error}") from error

    def _embed(self, texts: list[str], batch: int = 16) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), batch):
            part = texts[start:start + batch]
            data = self._post("/api/embed", {"model": self.embed_model, "input": part})
            if len(data.get("embeddings", [])) != len(part):
                raise OllamaError("Ollama returned the wrong number of embeddings")
            vectors.extend(data["embeddings"])
        return vectors

    # nomic-embed-text expects a task prefix on every text.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"search_query: {text}"])[0]

    def chat(self, system: str, user: str, schema: dict) -> str:
        """One answer that follows a JSON schema, as deterministic as possible."""
        data = self._post("/api/chat", {
            "model": self.llm_model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "format": schema,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 700},
        })
        content = data.get("message", {}).get("content", "")
        if not content:
            raise OllamaError("The language model returned an empty answer")
        return content