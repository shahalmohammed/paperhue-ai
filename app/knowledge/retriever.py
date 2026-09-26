"""
Retrieval: finds the parts of Paperhue's knowledge that answer a question.

`Retriever` is the contract used by the assistant.
`SemanticRetriever` searches by meaning (embeddings + vector DB), so
"when will my order arrive?" finds the "Shipping and delivery" section
even without matching words.
"""

from typing import Protocol

from app.knowledge.index import KnowledgeIndex
from app.knowledge.models import Chunk
from app.knowledge.vector_store import VectorStore
from app.llm.base import EmbeddingProvider


class Retriever(Protocol):
    async def retrieve(self, query: str) -> list[Chunk]: ...


class SemanticRetriever:
    def __init__(
        self,
        index: KnowledgeIndex,
        embedder: EmbeddingProvider,
        store: VectorStore,
        *,
        top_k: int,
        min_score: float,
        max_chars: int,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._store = store
        self._top_k = top_k
        self._min_score = min_score
        self._max_chars = max_chars

    async def retrieve(self, query: str) -> list[Chunk]:
        await self._index.ensure_built()

        vector = await self._embedder.embed_query(query)
        results = await self._store.search(vector, self._top_k)
        relevant = [r.chunk for r in results if r.score >= self._min_score]

        # The company overview always goes first, then the best matches.
        overview = self._index.overview
        ordered = ([overview] if overview else []) + [c for c in relevant if not overview or c.id != overview.id]

        selected: list[Chunk] = []
        used = 0
        for chunk in ordered:
            if used + len(chunk.text) > self._max_chars:
                continue
            selected.append(chunk)
            used += len(chunk.text)
        return selected
