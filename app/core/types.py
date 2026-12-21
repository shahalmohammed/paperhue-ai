from typing import Literal

from pydantic import BaseModel

Role = Literal["system", "user", "assistant"]

Channel = Literal["web", "whatsapp"]


class ChatMessage(BaseModel):
    role: Role
    content: str
