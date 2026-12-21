from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.dependencies import get_container
from app.container import Container

router = APIRouter(tags=["system"])


class HealthResponse(BaseModel):
    status: str
    chat_model: str
    embedding_model: str
    knowledge_indexed: bool
    knowledge_chunks: int
    whatsapp_enabled: bool
    whatsapp_voice_enabled: bool


@router.get("/health", response_model=HealthResponse)
async def health(container: Annotated[Container, Depends(get_container)]) -> HealthResponse:
    settings = container.settings
    return HealthResponse(
        status="ok",
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        knowledge_indexed=container.knowledge.ready,
        knowledge_chunks=container.knowledge.chunk_count,
        whatsapp_enabled=container.whatsapp is not None,
        whatsapp_voice_enabled=container.whatsapp is not None and container.whatsapp.voice_enabled,
    )
