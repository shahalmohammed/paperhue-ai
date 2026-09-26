"""
Ollama implementations of LLMProvider and EmbeddingProvider.
Ollama runs the models on your own machine: https://ollama.com
"""

from typing import Any

import httpx

from app.core.errors import LLMResponseError, LLMUnavailableError
from app.core.types import ChatMessage


class _OllamaHttp:
    """Shared HTTP handling: turns network/HTTP problems into typed errors."""

    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self._base_url = base_url

    async def post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        try:
            response = await self._client.post(url, json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"{url}: {exc!r}") from exc

        try:
            data = response.json()
        except ValueError:
            data = {}
        if response.status_code != 200:
            raise LLMResponseError(f"{url} returned {response.status_code}: {data.get('error', response.text)}")
        return data


class OllamaChatProvider:
    name = "ollama"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        model: str,
        timeout: float,
        temperature: float,
        max_tokens: int,
        context_window: int,
    ) -> None:
        self._http = _OllamaHttp(client, base_url)
        self._model = model
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._context_window = context_window

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        data = await self._http.post(
            "/api/chat",
            {
                "model": self._model,
                "messages": [m.model_dump() for m in messages],
                "stream": False,
                "options": {
                    "temperature": self._temperature if temperature is None else temperature,
                    "num_predict": max_tokens or self._max_tokens,
                    "num_ctx": self._context_window,
                },
            },
            self._timeout,
        )
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str):
            raise LLMResponseError("response has no message content")
        return content


class OllamaEmbeddingProvider:
    """
    Embeddings with a local model (default: nomic-embed-text).
    nomic-embed-text expects task prefixes, configurable in settings.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        model: str,
        timeout: float,
        document_prefix: str = "",
        query_prefix: str = "",
        batch_size: int = 32,
    ) -> None:
        self._http = _OllamaHttp(client, base_url)
        self._model = model
        self._timeout = timeout
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix
        self._batch_size = batch_size

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [self._document_prefix + t for t in texts[start : start + self._batch_size]]
            vectors.extend(await self._embed(batch))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([self._query_prefix + text]))[0]

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        data = await self._http.post("/api/embed", {"model": self._model, "input": inputs}, self._timeout)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise LLMResponseError("embedding response has the wrong shape")
        return embeddings
