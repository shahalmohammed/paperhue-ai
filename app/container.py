from dataclasses import dataclass, field
from functools import partial

import httpx

from app.assistant.conversation_store import InMemoryConversationStore
from app.assistant.service import AssistantService
from app.channels.whatsapp.client import WhatsAppClient
from app.channels.whatsapp.service import WhatsAppService
from app.config import Settings
from app.core.logging import get_logger
from app.core.rate_limit import RateLimiter
from app.knowledge.index import KnowledgeIndex
from app.knowledge.loader import load_documents
from app.knowledge.retriever import SemanticRetriever
from app.knowledge.vector_store import QdrantVectorStore, VectorStore
from app.llm.base import EmbeddingProvider, LLMProvider
from app.llm.ollama import OllamaChatProvider, OllamaEmbeddingProvider
from app.voice.base import SpeechToText, TextToSpeech

logger = get_logger(__name__)


@dataclass
class Container:
    settings: Settings
    assistant: AssistantService
    knowledge: KnowledgeIndex
    web_rate_limiter: RateLimiter
    whatsapp: WhatsAppService | None  # None when WhatsApp settings are missing
    speech_to_text: SpeechToText | None = None  # None when voice is off
    text_to_speech: TextToSpeech | None = None
    _closers: list = field(default_factory=list, repr=False)

    async def aclose(self) -> None:
        for close in reversed(self._closers):
            await close()


def build_container(
    settings: Settings,
    *,
    llm: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    vector_store: VectorStore | None = None,
    http: httpx.AsyncClient | None = None,
    speech_to_text: SpeechToText | None = None,
    text_to_speech: TextToSpeech | None = None,
) -> Container:
    http = http or httpx.AsyncClient()

    chat_model = llm or OllamaChatProvider(
        http,
        base_url=settings.ollama_url,
        model=settings.chat_model,
        timeout=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        context_window=settings.llm_context_window,
    )
    embedder = embedder or OllamaEmbeddingProvider(
        http,
        base_url=settings.ollama_url,
        model=settings.embedding_model,
        timeout=settings.llm_timeout_seconds,
        document_prefix=settings.embedding_document_prefix,
        query_prefix=settings.embedding_query_prefix,
    )

    if vector_store is None:
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        vector_store = QdrantVectorStore.create(
            url=settings.qdrant_url,
            path=None if settings.qdrant_url else str(settings.qdrant_path),
            collection=settings.qdrant_collection,
        )

    knowledge = KnowledgeIndex(
        load_documents=partial(load_documents, settings.knowledge_dir),
        embedder=embedder,
        store=vector_store,
        chunk_max_chars=settings.chunk_max_chars,
    )
    retriever = SemanticRetriever(
        knowledge,
        embedder,
        vector_store,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
        max_chars=settings.context_max_chars,
    )
    assistant = AssistantService(
        chat_model,
        retriever,
        max_messages=settings.conversation_max_messages,
        max_message_chars=settings.conversation_max_chars,
    )

    if settings.voice_enabled:
        # Imported here so the app runs without the voice libraries when voice is off.
        from app.voice.piper import PiperTextToSpeech
        from app.voice.whisper import WhisperSpeechToText

        speech_to_text = speech_to_text or WhisperSpeechToText(
            model=settings.whisper_model,
            detect_model=settings.whisper_detect_model,
            languages=settings.voice_languages,
            download_dir=settings.voice_models_dir / "whisper",
            max_seconds=settings.voice_max_seconds,
        )
        text_to_speech = text_to_speech or PiperTextToSpeech(
            malayalam_voice=settings.tts_voice_malayalam,
            english_voice=settings.tts_voice_english,
            download_dir=settings.voice_models_dir / "piper",
        )

    whatsapp: WhatsAppService | None = None
    if settings.whatsapp_enabled:
        assert settings.whatsapp_token and settings.whatsapp_verify_token and settings.whatsapp_phone_number_id
        whatsapp = WhatsAppService(
            assistant=assistant,
            client=WhatsAppClient(
                http,
                access_token=settings.whatsapp_token.get_secret_value(),
                phone_number_id=settings.whatsapp_phone_number_id,
                api_version=settings.whatsapp_api_version,
                graph_url=settings.whatsapp_graph_url,
            ),
            conversations=InMemoryConversationStore(
                max_messages=settings.conversation_max_messages,
                ttl_seconds=settings.conversation_ttl_minutes * 60,
            ),
            verify_token=settings.whatsapp_verify_token.get_secret_value(),
            app_secret=settings.whatsapp_app_secret.get_secret_value() if settings.whatsapp_app_secret else None,
            speech_to_text=speech_to_text,
            text_to_speech=text_to_speech,
            voice_reply_with_text=settings.voice_reply_with_text,
        )
    else:
        logger.info("WhatsApp disabled (WHATSAPP_TOKEN / WHATSAPP_PHONE_NUMBER_ID / WHATSAPP_VERIFY_TOKEN not set)")

    return Container(
        settings=settings,
        assistant=assistant,
        knowledge=knowledge,
        web_rate_limiter=RateLimiter(settings.rate_limit_per_minute, 60),
        whatsapp=whatsapp,
        speech_to_text=speech_to_text,
        text_to_speech=text_to_speech,
        _closers=[http.aclose, vector_store.close],
    )
