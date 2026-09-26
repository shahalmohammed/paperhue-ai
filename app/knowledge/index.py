"""
KnowledgeIndex: turns the knowledge folder into a searchable vector index.

Built at startup. If Ollama isn't running yet, it is built automatically
on the first question instead, so the API still starts.
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.core.errors import AppError, KnowledgeUnavailableError
from app.core.logging import get_logger
from app.knowledge.chunker import chunk_documents
from app.knowledge.loader import OVERVIEW_FILE
from app.knowledge.models import Chunk, Document
from app.knowledge.vector_store import VectorStore
from app.llm.base import EmbeddingProvider

logger = get_logger(__name__)


@dataclass(frozen=True)
class IndexStats:
    documents: int
    chunks: int
    seconds: float


class KnowledgeIndex:
    def __init__(
        self,
        load_documents: Callable[[], list[Document]],
        embedder: EmbeddingProvider,
        store: VectorStore,
        chunk_max_chars: int,
    ) -> None:
        self._load_documents = load_documents
        self._embedder = embedder
        self._store = store
        self._chunk_max_chars = chunk_max_chars
        self._chunks: list[Chunk] = []
        self._ready = False
        self._lock = asyncio.Lock()

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def overview(self) -> Chunk | None:
        """First chunk of paperhue.md (the company overview); always given to the AI."""
        first = self._chunks[0] if self._chunks else None
        return first if first and first.source == OVERVIEW_FILE else None

    async def build(self) -> IndexStats:
        """(Re)builds the index from the knowledge folder."""
        async with self._lock:
            started = time.perf_counter()
            documents = self._load_documents()
            chunks = chunk_documents(documents, self._chunk_max_chars)
            vectors = await self._embedder.embed_documents([c.text for c in chunks]) if chunks else []
            await self._store.replace_all(chunks, vectors)
            self._chunks, self._ready = chunks, True
            stats = IndexStats(len(documents), len(chunks), round(time.perf_counter() - started, 2))
            logger.info("knowledge indexed", extra=vars(stats))
            return stats

    async def ensure_built(self) -> None:
        if self._ready:
            return
        try:
            await self.build()
        except AppError:
            raise
        except Exception as exc:  # e.g. missing folder
            raise KnowledgeUnavailableError(f"indexing failed: {exc!r}") from exc
