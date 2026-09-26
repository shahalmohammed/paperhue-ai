"""Request/response contract of the website chat API."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=50)

    model_config = {
        "json_schema_extra": {
            "examples": [{"messages": [{"role": "user", "content": "How long does shipping take?"}]}]
        }
    }


class ChatResponse(BaseModel):
    reply: str


class ErrorResponse(BaseModel):
    error: str
    code: str
