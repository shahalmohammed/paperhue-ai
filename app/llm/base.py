"""
AI model contracts.

Business logic depends only on these interfaces, never on Ollama directly,
so the model runtime can be swapped without touching the assistant.
"""

from typing import Protocol

from app.core.types import ChatMessage


class LLMProvider(Protocol):
    name: str

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Returns the model's reply to a conversation."""
        ...


class EmbeddingProvider(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectors for knowledge chunks (stored in the vector database)."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Vector for a customer question (used to search)."""
        ...
