"""Shared domain types used across every layer."""

from typing import Literal

from pydantic import BaseModel

Role = Literal["system", "user", "assistant"]

# Where a conversation happens. Controls reply style.
Channel = Literal["web", "whatsapp"]


class ChatMessage(BaseModel):
    role: Role
    content: str
