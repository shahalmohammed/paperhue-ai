"""
Application settings.

The ONLY place that reads environment variables / the .env file.
Values are validated at startup; a wrong value stops the app with a clear message.
"""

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
    # Websites allowed to call the API from the browser (comma-separated in .env)
    allowed_origins: Annotated[list[str], NoDecode] = ["http://localhost:4321"]

    # --- AI model (Ollama) ----------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:3b"
    embedding_model: str = "nomic-embed-text"
    embedding_document_prefix: str = "search_document: "
    embedding_query_prefix: str = "search_query: "
    llm_timeout_seconds: float = Field(default=120, gt=0)
    llm_temperature: float = Field(default=0.3, ge=0, le=2)
    llm_max_tokens: int = Field(default=400, gt=0)
    llm_context_window: int = Field(default=4096, gt=0)

    # --- Knowledge & search ----------------------------------------------------
    knowledge_dir: Path = Path("knowledge")
    qdrant_url: str | None = None  # use a Qdrant server; if empty, an embedded DB is used
    qdrant_path: Path = Path("data/qdrant")  # embedded DB location
    qdrant_collection: str = "paperhue_knowledge"
    chunk_max_chars: int = Field(default=900, gt=100)
    retrieval_top_k: int = Field(default=5, gt=0)
    retrieval_min_score: float = Field(default=0.3, ge=0, le=1)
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

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip().rstrip("/") for origin in value.split(",") if origin.strip()]
        return value

    @field_validator(
        "qdrant_url", "whatsapp_token", "whatsapp_phone_number_id",
        "whatsapp_verify_token", "whatsapp_app_secret", mode="before",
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
