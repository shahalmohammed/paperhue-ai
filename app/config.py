from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- App -----------------------------------------------------------------
    app_name: str = "Paperhue AI"
    environment: Literal["development", "production"] = "development"
    log_level: str = "INFO"
    allowed_origins: Annotated[list[str], NoDecode] = ["http://localhost:4321"]

    # --- AI model (Ollama) ----------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:3b"
    # bge-m3 understands Malayalam and English (and many more languages)
    embedding_model: str = "bge-m3"
    # Some models need task prefixes; nomic-embed-text: "search_document: " / "search_query: "
    embedding_document_prefix: str = ""
    embedding_query_prefix: str = ""
    llm_timeout_seconds: float = Field(default=120, gt=0)
    llm_temperature: float = Field(default=0.3, ge=0, le=2)
    llm_max_tokens: int = Field(default=400, gt=0)
    llm_context_window: int = Field(default=4096, gt=0)

    # --- Knowledge & search ----------------------------------------------------
    knowledge_dir: Path = Path("knowledge")
    qdrant_url: str | None = None  # use a Qdrant server; if empty, an embedded DB is used
    qdrant_path: Path = Path("data/qdrant")
    qdrant_collection: str = "paperhue_knowledge"
    chunk_max_chars: int = Field(default=900, gt=100)
    retrieval_top_k: int = Field(default=5, gt=0)
    # Tuned for bge-m3: a misspelled real question ("Who is rhe founder?") scored 0.29 for the right section.
    # Off-topic questions pass anyway; the prompt makes the AI say "not sure" when the info is missing.
    retrieval_min_score: float = Field(default=0.2, ge=0, le=1)
    context_max_chars: int = Field(default=5000, gt=0)

    # --- Conversations ---------------------------------------------------------
    conversation_max_messages: int = Field(default=6, gt=0)
    conversation_max_chars: int = Field(default=1000, gt=0)
    conversation_ttl_minutes: int = Field(default=30, gt=0)

    # --- Protection --------------------------------------------------------------
    rate_limit_per_minute: int = Field(default=20, gt=0)  # website chat, per visitor IP

    # --- WhatsApp Cloud API ----------------------------------------------------
    whatsapp_token: SecretStr | None = None
    whatsapp_phone_number_id: str | None = None
    whatsapp_verify_token: SecretStr | None = None
    whatsapp_app_secret: SecretStr | None = None
    whatsapp_api_version: str = "v23.0"
    whatsapp_graph_url: str = "https://graph.facebook.com"

    # --- Voice notes (WhatsApp) -------------------------------------------------
    voice_enabled: bool = False
    # large-v3-turbo is the smallest model that writes Malayalam well.
    whisper_model: str = "large-v3-turbo"
    # Only decides the language (much faster). Empty = use whisper_model.
    whisper_detect_model: str | None = "small"
    # Languages customers speak (comma-separated). The FIRST one is used when unsure.
    voice_languages: Annotated[list[str], NoDecode] = ["ml", "en"]
    voice_max_seconds: int = Field(default=120, gt=0)
    tts_voice_malayalam: str = "ml_IN-arjun-medium"
    tts_voice_english: str = "en_US-lessac-medium"
    voice_models_dir: Path = Path("data/voice-models")
    # Also send the reply as text under the voice note (always done when it contains a link)
    voice_reply_with_text: bool = False

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip().rstrip("/") for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("voice_languages", mode="before")
    @classmethod
    def _split_languages(cls, value: object) -> object:
        if isinstance(value, str):
            return [language.strip().lower() for language in value.split(",") if language.strip()]
        return value

    @field_validator(
        "qdrant_url", "whatsapp_token", "whatsapp_phone_number_id",
        "whatsapp_verify_token", "whatsapp_app_secret", "whisper_detect_model", mode="before",
    )
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        """Treats `KEY=` (empty) in .env as "not set"."""
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("ollama_url", "whatsapp_graph_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def whatsapp_enabled(self) -> bool:
        return all(
            (
                self.whatsapp_token and self.whatsapp_token.get_secret_value(),
                self.whatsapp_phone_number_id,
                self.whatsapp_verify_token and self.whatsapp_verify_token.get_secret_value(),
            )
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
