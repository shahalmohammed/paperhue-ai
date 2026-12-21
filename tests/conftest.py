"""
Shared test fixtures.

The real application is built with the real wiring, except:
  - FakeLLM          instead of Ollama chat (instant, predictable answers)
  - FakeEmbedder     instead of Ollama embeddings (bag-of-words vectors)
  - in-memory Qdrant instead of the on-disk database
  - a mock HTTP transport that records WhatsApp API calls
  - FakeSpeechToText / FakeTextToSpeech instead of Whisper / Piper (voice tests only)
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
from app.voice.base import Transcript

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


class FakeSpeechToText:
    def __init__(self, text: str = "How long is delivery?", language: str = "en") -> None:
        self.transcript = Transcript(text=text, language=language)
        self.received: list[bytes] = []
        self.error: Exception | None = None

    async def warm_up(self) -> None:
        pass

    async def transcribe(self, audio: bytes) -> Transcript:
        self.received.append(audio)
        if self.error:
            raise self.error
        return self.transcript


class FakeTextToSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.error: Exception | None = None

    async def warm_up(self) -> None:
        pass

    async def synthesize(self, text: str) -> bytes:
        self.spoken.append(text)
        if self.error:
            raise self.error
        return b"OggS-reply"


class WhatsAppRecorder:
    """Mock transport for the Meta Graph API; records every call."""

    MEDIA_URL = "https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=1"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.downloads: list[str] = []
        self.uploads: list[bytes] = []
        self.media_available = True

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":  # media download: first the URL, then the file
            self.downloads.append(str(request.url))
            if not self.media_available:
                return httpx.Response(404, json={"error": "not found"})
            if request.url.host == "lookaside.fbsbx.com":
                return httpx.Response(200, content=b"OggS-voice-note")
            return httpx.Response(200, json={"url": self.MEDIA_URL})
        if request.url.path.endswith("/media"):  # media upload (multipart)
            self.uploads.append(request.content)
            return httpx.Response(200, json={"id": "media.out"})
        self.calls.append({"url": str(request.url), "auth": request.headers.get("authorization"), **json.loads(request.content)})
        return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})

    @property
    def texts(self) -> list[tuple[str, str]]:
        return [(c["to"], c["text"]["body"]) for c in self.calls if c.get("type") == "text"]

    @property
    def audios(self) -> list[tuple[str, str]]:
        """Voice notes sent: (to, media id). Plain audio files (without `voice: true`) are not counted."""
        return [(c["to"], c["audio"]["id"]) for c in self.calls if c.get("type") == "audio" and c["audio"].get("voice")]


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
def fake_stt() -> FakeSpeechToText:
    return FakeSpeechToText()


@pytest.fixture
def fake_tts() -> FakeTextToSpeech:
    return FakeTextToSpeech()


def _build(settings, fake_llm, fake_embedder, whatsapp_api, **voice) -> Container:
    return build_container(
        settings,
        llm=fake_llm,
        embedder=fake_embedder,
        vector_store=QdrantVectorStore.create(url=None, path=None, collection="test"),
        http=httpx.AsyncClient(transport=httpx.MockTransport(whatsapp_api.handler)),
        **voice,
    )


@pytest.fixture
def container(settings, fake_llm, fake_embedder, whatsapp_api) -> Container:
    return _build(settings, fake_llm, fake_embedder, whatsapp_api)


@pytest.fixture
def client(container) -> TestClient:
    with TestClient(create_app(container=container)) as test_client:
        yield test_client


@pytest.fixture
def voice_client(settings, fake_llm, fake_embedder, whatsapp_api, fake_stt, fake_tts) -> TestClient:
    """Like `client`, with voice notes enabled (fake speech engines)."""
    container = _build(settings, fake_llm, fake_embedder, whatsapp_api, speech_to_text=fake_stt, text_to_speech=fake_tts)
    with TestClient(create_app(container=container)) as test_client:
        yield test_client
