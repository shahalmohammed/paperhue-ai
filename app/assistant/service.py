"""
AssistantService: the core use case.
"Given a conversation and a channel, produce Paperhue's reply."

Depends only on interfaces (LLMProvider, Retriever), so it knows nothing
about Ollama, Qdrant, FastAPI or WhatsApp.
"""

import time

from app.assistant.prompt import build_system_prompt
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.core.types import Channel, ChatMessage
from app.knowledge.retriever import Retriever
from app.llm.base import LLMProvider

logger = get_logger(__name__)

FALLBACK_REPLY = "Sorry, I couldn't find an answer. Please contact Paperhue directly."


class AssistantService:
    def __init__(
        self,
        llm: LLMProvider,
        retriever: Retriever,
        *,
        max_messages: int,
        max_message_chars: int,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._max_messages = max_messages
        self._max_message_chars = max_message_chars

    async def reply(self, history: list[ChatMessage], channel: Channel) -> str:
        conversation = self._prepare(history)
        question = conversation[-1].content

        started = time.perf_counter()
        knowledge = await self._retriever.retrieve(question)
        system = ChatMessage(role="system", content=build_system_prompt(channel, knowledge))
        answer = (await self._llm.chat([system, *conversation])).strip()

        logger.info(
            "reply generated",
            extra={
                "channel": channel,
                "provider": self._llm.name,
                "sources": [c.id for c in knowledge],
                "ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return answer or FALLBACK_REPLY

    def _prepare(self, history: list[ChatMessage]) -> list[ChatMessage]:
        """Keeps recent user/assistant turns, trims long messages, requires a user question last."""
        conversation = [
            ChatMessage(role=m.role, content=m.content.strip()[: self._max_message_chars])
            for m in history
            if m.role in ("user", "assistant") and m.content.strip()
        ][-self._max_messages :]

        if not conversation or conversation[-1].role != "user":
            raise ValidationError("conversation must end with a user message")
        return conversation
