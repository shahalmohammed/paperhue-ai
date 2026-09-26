"""
Conversation memory for channels where the server must remember the chat
(WhatsApp). The website keeps its own history in the browser.

`ConversationStore` is the contract; swap `InMemoryConversationStore`
for a Redis/SQLite version to keep memory across restarts.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from app.core.types import ChatMessage


class ConversationStore(Protocol):
    def get(self, conversation_id: str) -> list[ChatMessage]: ...

    def append(self, conversation_id: str, message: ChatMessage) -> None: ...

    def pop_last(self, conversation_id: str) -> None:
        """Removes the last message (e.g. a question the AI failed to answer)."""
        ...


@dataclass
class _Entry:
    messages: list[ChatMessage] = field(default_factory=list)
    updated_at: float = 0.0


class InMemoryConversationStore:
    def __init__(
        self,
        max_messages: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_messages = max_messages
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: dict[str, _Entry] = {}

    def get(self, conversation_id: str) -> list[ChatMessage]:
        self._evict_expired()
        entry = self._entries.get(conversation_id)
        return list(entry.messages) if entry else []

    def append(self, conversation_id: str, message: ChatMessage) -> None:
        self._evict_expired()
        entry = self._entries.setdefault(conversation_id, _Entry())
        entry.messages.append(message)
        del entry.messages[: -self._max_messages]
        entry.updated_at = self._clock()

    def pop_last(self, conversation_id: str) -> None:
        entry = self._entries.get(conversation_id)
        if entry and entry.messages:
            entry.messages.pop()

    def _evict_expired(self) -> None:
        cutoff = self._clock() - self._ttl
        for key in [k for k, e in self._entries.items() if e.updated_at < cutoff]:
            del self._entries[key]
