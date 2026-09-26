"""Website chat endpoint: POST /api/chat"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import get_assistant, get_web_rate_limiter
from app.assistant.service import AssistantService
from app.channels.web.schemas import ChatRequest, ChatResponse, ErrorResponse
from app.core.errors import RateLimitError
from app.core.rate_limit import RateLimiter
from app.core.types import ChatMessage

router = APIRouter(prefix="/api", tags=["website chat"])


def enforce_rate_limit(
    request: Request,
    limiter: Annotated[RateLimiter, Depends(get_web_rate_limiter)],
) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if not limiter.allow(client_ip):
        raise RateLimitError(f"rate limit exceeded for {client_ip}")


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={400: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    dependencies=[Depends(enforce_rate_limit)],
    summary="Ask the Paperhue assistant",
)
async def chat(
    body: ChatRequest,
    assistant: Annotated[AssistantService, Depends(get_assistant)],
) -> ChatResponse:
    history = [ChatMessage(role=m.role, content=m.content) for m in body.messages]
    return ChatResponse(reply=await assistant.reply(history, "web"))
