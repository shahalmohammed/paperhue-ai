import asyncio
import uuid
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.knowledge.models import Chunk, ScoredChunk


class VectorStore(Protocol):
    async def replace_all(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Deletes everything and stores the given chunks."""
        ...

    async def search(self, vector: list[float], limit: int) -> list[ScoredChunk]: ...

    async def close(self) -> None: ...


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self._client = client
        self._collection = collection

    @classmethod
    def create(cls, *, url: str | None, path: str | None, collection: str) -> "QdrantVectorStore":
        """Qdrant server when `url` is set, otherwise embedded storage at `path` (or in memory)."""
        if url:
            client = QdrantClient(url=url)
        elif path:
            client = QdrantClient(path=path)
        else:
            client = QdrantClient(location=":memory:")
        return cls(client, collection)

    async def replace_all(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        await asyncio.to_thread(self._replace_all_sync, chunks, vectors)

    async def search(self, vector: list[float], limit: int) -> list[ScoredChunk]:
        return await asyncio.to_thread(self._search_sync, vector, limit)

    async def close(self) -> None:
        await asyncio.to_thread(self._client.close)

    # --- sync internals (qdrant-client local mode is synchronous) -----------------

    def _replace_all_sync(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if self._client.collection_exists(self._collection):
            self._close_local_collection()
            self._client.delete_collection(self._collection)
        if not chunks:
            return
        self._client.create_collection(
            self._collection,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )
        self._client.upsert(
            self._collection,
            points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.id)),
                    vector=vector,
                    payload={"chunk_id": chunk.id, "source": chunk.source, "text": chunk.text},
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )

    def _close_local_collection(self) -> None:
        """
        Embedded (on-disk) mode only. qdrant-client deletes a collection's folder while its
        database file is still open; on Windows that silently fails and the old points come
        back on recreate (breaking a switch to a model with a different vector size).
        Closing the file first lets the delete work. No-op for a Qdrant server.
        """
        local = getattr(self._client, "_client", None)
        collection = getattr(local, "collections", {}).get(self._collection)
        if collection is not None and hasattr(collection, "close"):
            collection.close()

    def _search_sync(self, vector: list[float], limit: int) -> list[ScoredChunk]:
        if not self._client.collection_exists(self._collection):
            return []
        points = self._client.query_points(self._collection, query=vector, limit=limit, with_payload=True).points
        return [
            ScoredChunk(
                chunk=Chunk(id=p.payload["chunk_id"], source=p.payload["source"], text=p.payload["text"]),
                score=float(p.score),
            )
            for p in points
            if p.payload
        ]
