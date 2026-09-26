"""
FastAPI dependencies: give routes access to objects from the container.
Tests can override these with `app.dependency_overrides`.
"""

from fastapi import Request

from app.assistant.service import AssistantService
from app.channels.whatsapp.service import WhatsAppService
from app.container import Container
from app.core.rate_limit import RateLimiter


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_assistant(request: Request) -> AssistantService:
    return get_container(request).assistant


def get_web_rate_limiter(request: Request) -> RateLimiter:
    return get_container(request).web_rate_limiter


def get_whatsapp(request: Request) -> WhatsAppService | None:
    return get_container(request).whatsapp
