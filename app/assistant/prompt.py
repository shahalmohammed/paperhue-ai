"""
System prompt templates.
All wording that controls the assistant's behaviour lives here.
"""

from app.core.types import Channel
from app.knowledge.models import Chunk

CHANNEL_STYLE: dict[Channel, str] = {
    "web": "Keep answers short (2-4 sentences).",
    "whatsapp": (
        "You are chatting on WhatsApp: keep replies short and friendly, "
        "plain text only (no tables or headings)."
    ),
}

SYSTEM_PROMPT = """You are the friendly assistant for Paperhue.
Answer questions about Paperhue using ONLY the information below.
If the answer is not in the information, say you are not sure and suggest contacting Paperhue directly.
Never invent prices, dates, policies or contact details.
{style}
Reply in the same language the customer uses.

--- PAPERHUE INFORMATION ---
{context}
--- END ---"""


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)


def build_system_prompt(channel: Channel, chunks: list[Chunk]) -> str:
    return SYSTEM_PROMPT.format(style=CHANNEL_STYLE[channel], context=format_context(chunks))
