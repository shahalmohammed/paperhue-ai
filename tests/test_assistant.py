import pytest

from app.assistant.conversation_store import InMemoryConversationStore
from app.assistant.service import FALLBACK_REPLY, AssistantService
from app.core.errors import ValidationError
from app.core.rate_limit import RateLimiter
from app.core.types import ChatMessage
from app.knowledge.models import Chunk
from tests.conftest import FakeLLM


class StaticRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def retrieve(self, query: str) -> list[Chunk]:
        self.queries.append(query)
        return [Chunk("paperhue.md#1", "paperhue.md", "## Shipping\nDelivery takes 3-5 days.")]


def make_service(llm=None, max_messages=4, max_chars=20, retriever=None):
    return AssistantService(
        llm or FakeLLM(), retriever or StaticRetriever(), max_messages=max_messages, max_message_chars=max_chars
    )


def user(text):
    return ChatMessage(role="user", content=text)


async def test_reply_includes_knowledge_in_system_prompt_and_trims_answer():
    llm = FakeLLM()
    reply = await make_service(llm).reply([user("shipping?")], "web")

    assert reply == "Fake answer"
    system, question = llm.calls[0]
    assert system.role == "system" and "Delivery takes 3-5 days." in system.content
    assert question == user("shipping?")


async def test_whatsapp_channel_uses_whatsapp_style():
    llm = FakeLLM()
    await make_service(llm).reply([user("hi")], "whatsapp")
    assert "WhatsApp" in llm.calls[0][0].content


async def test_history_is_limited_and_messages_are_shortened():
    llm = FakeLLM()
    history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"message {i} " + "x" * 50) for i in range(9)
    ]
    await make_service(llm).reply(history, "web")
    sent = llm.calls[0][1:]
    assert len(sent) == 4
    assert all(len(m.content) <= 20 for m in sent)


async def test_search_uses_the_question_and_the_previous_question():
    """Follow-ups like "who is the founder?" keep the topic of the earlier message."""
    retriever = StaticRetriever()
    service = make_service(retriever=retriever, max_messages=6, max_chars=1000)

    await service.reply([user("What is paperhue")], "web")
    await service.reply(
        [
            user("Do you ship to Delhi?"),
            ChatMessage(role="assistant", content="Yes, we ship across India."),
            user("What is paperhue"),
            ChatMessage(role="assistant", content="An online store."),
            user("Who is rhe founder?"),
        ],
        "web",
    )
    assert retriever.queries == ["What is paperhue", "What is paperhue\nWho is rhe founder?"]


async def test_conversation_must_end_with_a_user_question():
    with pytest.raises(ValidationError):
        await make_service().reply([ChatMessage(role="assistant", content="hello")], "web")


async def test_empty_model_answer_uses_fallback():
    assert await make_service(FakeLLM(reply="   ")).reply([user("hi")], "web") == FALLBACK_REPLY


# --- conversation store ------------------------------------------------------------


def test_store_keeps_only_latest_messages():
    store = InMemoryConversationStore(max_messages=2, ttl_seconds=60)
    for text in ("1", "2", "3"):
        store.append("a", user(text))
    assert [m.content for m in store.get("a")] == ["2", "3"]


def test_store_forgets_after_ttl():
    now = [0.0]
    store = InMemoryConversationStore(max_messages=10, ttl_seconds=1, clock=lambda: now[0])
    store.append("a", user("hi"))
    now[0] = 5
    assert store.get("a") == []


def test_store_returns_a_copy():
    store = InMemoryConversationStore(max_messages=10, ttl_seconds=60)
    store.append("a", user("hi"))
    store.get("a").append(user("hack"))
    assert len(store.get("a")) == 1


# --- rate limiter ------------------------------------------------------------------


def test_rate_limiter_blocks_then_recovers():
    now = [0.0]
    limiter = RateLimiter(limit=2, window_seconds=60, clock=lambda: now[0])
    assert limiter.allow("ip") and limiter.allow("ip")
    assert not limiter.allow("ip")
    assert limiter.allow("other-ip")
    now[0] = 61
    assert limiter.allow("ip")
