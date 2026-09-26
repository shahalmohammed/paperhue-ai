"""
Shared test fixtures.

The real application is built with the real wiring, except:
  - FakeLLM          instead of Ollama chat (instant, predictable answers)
  - FakeEmbedder     instead of Ollama embeddings (bag-of-words vectors)
  - in-memory Qdrant instead of the on-disk database
  - a mock HTTP transport that records WhatsApp API calls
"""

import hashlib
import json
import math
import re
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import Container, build_container
from app.core.types import ChatMessage
from app.knowledge.vector_store import QdrantVectorStore
from app.main import create_app

KNOWLEDGE = """# About Paperhue
Paperhue makes handmade paper notebooks and stationery in Kerala.

## Shipping and delivery
We ship across India. Delivery takes 3-5 working days. Shipping is free above Rs 999.

## Returns and refunds
Damaged products can be returned within 7 days for a full refund.

## Contact
Email hello@paperhue.test, WhatsApp +91 90000 00000.
"""


class FakeLLM:
    name = "fake"

    def __init__(self, reply: str = "  Fake answer  ") -> None:
        self.reply = reply
        self.calls: list[list[ChatMessage]] = []
        self.error: Exception | None = None

    async def chat(self, messages, *, temperature=None, max_tokens=None) -> str:
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.reply


class FakeEmbedder:
    """Deterministic bag-of-words vectors: texts sharing words get similar vectors."""

    DIM = 256

    def __init__(self) -> None:
        self.document_calls = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class WhatsAppRecorder:
    """Mock transport for the Meta Graph API; records every call."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append({"url": str(request.url), "auth": request.headers.get("authorization"), **json.loads(request.content)})
        return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})

    @property
    def texts(self) -> list[tuple[str, str]]:
        return [(c["to"], c["text"]["body"]) for c in self.calls if c.get("type") == "text"]


@pytest.fixture
def knowledge_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "knowledge"
    directory.mkdir()
    (directory / "paperhue.md").write_text(KNOWLEDGE, encoding="utf-8")
    return directory


@pytest.fixture
def settings(knowledge_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        knowledge_dir=knowledge_dir,
        allowed_origins=["https://paperhue.com"],
        rate_limit_per_minute=5,
        whatsapp_token="test-token",
        whatsapp_phone_number_id="12345",
        whatsapp_verify_token="verify-me",
        whatsapp_app_secret="app-secret",
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def whatsapp_api() -> WhatsAppRecorder:
    return WhatsAppRecorder()


@pytest.fixture
def container(settings, fake_llm, fake_embedder, whatsapp_api) -> Container:
    return build_container(
        settings,
        llm=fake_llm,
        embedder=fake_embedder,
        vector_store=QdrantVectorStore.create(url=None, path=None, collection="test"),
        http=httpx.AsyncClient(transport=httpx.MockTransport(whatsapp_api.handler)),
    )


@pytest.fixture
def client(container) -> TestClient:
    with TestClient(create_app(container=container)) as test_client:
        yield test_client
