"""Knowledge layer data types."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    source: str  # e.g. "paperhue.md" or "products/notebooks.md"
    content: str  # raw Markdown / text


@dataclass(frozen=True)
class Chunk:
    id: str  # stable id, e.g. "paperhue.md#2"
    source: str
    text: str


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # similarity, 0..1 (higher = more relevant)
