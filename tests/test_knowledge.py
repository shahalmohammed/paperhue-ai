from pathlib import Path

import pytest

from app.config import Settings
from app.knowledge.chunker import chunk_document, clean_markdown
from app.knowledge.index import KnowledgeIndex
from app.knowledge.loader import load_documents
from app.knowledge.models import Chunk, Document
from app.knowledge.retriever import SemanticRetriever
from app.knowledge.vector_store import QdrantVectorStore
from tests.conftest import KNOWLEDGE, FakeEmbedder


# --- chunker -------------------------------------------------------------------


def test_clean_markdown_removes_frontmatter_and_comments():
    text = "---\ntitle: x\n---\n# Hi\n<!-- secret -->\nHello"
    cleaned = clean_markdown(text)
    assert "title" not in cleaned and "secret" not in cleaned
    assert cleaned.startswith("# Hi")


def test_chunks_split_by_heading_with_stable_ids():
    chunks = chunk_document(Document("paperhue.md", KNOWLEDGE), max_chars=900)
    assert [c.text.splitlines()[0] for c in chunks] == [
        "# About Paperhue",
        "## Shipping and delivery",
        "## Returns and refunds",
        "## Contact",
    ]
    assert chunks[1].id == "paperhue.md#1"


def test_chunks_respect_max_size():
    text = "\n\n".join(["a" * 60, "b" * 60, "c" * 60])
    chunks = chunk_document(Document("x.md", text), max_chars=130)
    assert len(chunks) == 2
    assert all(len(c.text) <= 130 for c in chunks)


# --- loader --------------------------------------------------------------------


def test_loader_puts_overview_first_and_ignores_other_files(tmp_path: Path):
    (tmp_path / "faq.md").write_text("# FAQ")
    (tmp_path / "paperhue.md").write_text("# About")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "notebooks.txt").write_text("Notebooks")

    assert [d.source for d in load_documents(tmp_path)] == ["paperhue.md", "faq.md", "products/notebooks.txt"]


def test_loader_fails_clearly_when_folder_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Knowledge folder not found"):
        load_documents(tmp_path / "missing")


# --- index + semantic retriever -------------------------------------------------


async def make_retriever(max_chars=5000, min_score=0.1):
    embedder = FakeEmbedder()
    store = QdrantVectorStore.create(url=None, path=None, collection="t")
    index = KnowledgeIndex(lambda: [Document("paperhue.md", KNOWLEDGE)], embedder, store, chunk_max_chars=900)
    retriever = SemanticRetriever(index, embedder, store, top_k=3, min_score=min_score, max_chars=max_chars)
    return index, retriever, embedder


async def test_retriever_returns_overview_first_then_best_match():
    _, retriever, _ = await make_retriever()
    chunks = await retriever.retrieve("How many days does delivery take?")
    assert chunks[0].id == "paperhue.md#0"  # overview is always included
    assert chunks[1].id == "paperhue.md#1"  # shipping section is the best match


async def test_retriever_builds_index_lazily_once():
    index, retriever, embedder = await make_retriever()
    assert not index.ready
    await retriever.retrieve("refund")
    await retriever.retrieve("email")
    assert index.ready and embedder.document_calls == 1


async def test_retriever_respects_character_budget():
    _, retriever, _ = await make_retriever(max_chars=150)
    chunks = await retriever.retrieve("shipping refund contact")
    assert sum(len(c.text) for c in chunks) <= 150


async def test_on_disk_rebuild_replaces_everything_even_with_a_new_vector_size(tmp_path: Path):
    """Switching embedding model changes the vector size; removed sections must not linger."""
    first = QdrantVectorStore.create(url=None, path=str(tmp_path), collection="t")
    old = [Chunk(f"a.md#{i}", "a.md", f"old {i}") for i in range(3)]
    await first.replace_all(old, [[1.0, 0.0, 0.0]] * 3)
    await first.close()

    store = QdrantVectorStore.create(url=None, path=str(tmp_path), collection="t")
    await store.replace_all([Chunk("a.md#0", "a.md", "new")], [[1.0, 0.0, 0.0, 0.0, 0.0]])
    await store.replace_all([Chunk("a.md#0", "a.md", "newer")], [[0.0, 1.0, 0.0, 0.0, 0.0]])  # rebuild again

    hits = await store.search([0.0, 1.0, 0.0, 0.0, 0.0], limit=10)
    assert [(h.chunk.id, h.chunk.text) for h in hits] == [("a.md#0", "newer")]
    await store.close()


async def test_irrelevant_question_gets_only_the_overview():
    _, retriever, _ = await make_retriever(min_score=0.5)
    chunks = await retriever.retrieve("xyzzy quantum banana")
    assert [c.id for c in chunks] == ["paperhue.md#0"]


def test_settings_turn_empty_env_values_into_none():
    s = Settings(_env_file=None, whatsapp_token="", qdrant_url=" ", allowed_origins="https://a.com/, https://b.com")
    assert s.whatsapp_token is None and s.qdrant_url is None and not s.whatsapp_enabled
    assert s.allowed_origins == ["https://a.com", "https://b.com"]
