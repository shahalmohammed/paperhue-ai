"""
WhatsApp webhook endpoints.
    GET  /api/whatsapp/webhook  -> Meta verifies the URL (once)
    POST /api/whatsapp/webhook  -> Meta delivers incoming messages
"""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request
from fastapi.responses import PlainTextResponse

from app.api.dependencies import get_whatsapp
from app.channels.whatsapp.service import WhatsAppService

router = APIRouter(prefix="/api/whatsapp", tags=["whatsapp"])

NOT_CONFIGURED = PlainTextResponse("WhatsApp is not configured", status_code=503)


@router.get("/webhook", response_class=PlainTextResponse, summary="Webhook verification (called by Meta)")
async def verify_webhook(
    whatsapp: Annotated[WhatsAppService | None, Depends(get_whatsapp)],
    mode: Annotated[str | None, Query(alias="hub.mode")] = None,
    token: Annotated[str | None, Query(alias="hub.verify_token")] = None,
    challenge: Annotated[str | None, Query(alias="hub.challenge")] = None,
) -> PlainTextResponse:
    if whatsapp is None:
        return NOT_CONFIGURED
    answer = whatsapp.verify_webhook(mode, token, challenge)
    return PlainTextResponse(answer) if answer else PlainTextResponse("Forbidden", status_code=403)


@router.post("/webhook", response_class=PlainTextResponse, summary="Incoming messages (called by Meta)")
async def receive_webhook(
    request: Request,
    background: BackgroundTasks,
    whatsapp: Annotated[WhatsAppService | None, Depends(get_whatsapp)],
) -> PlainTextResponse:
    if whatsapp is None:
        return NOT_CONFIGURED

    new_messages = whatsapp.accept(await request.body(), request.headers.get("x-hub-signature-256"))
    # Meta expects a fast 200 OK; the AI answers in the background.
    for message in new_messages:
        background.add_task(whatsapp.handle_message, message)
    return PlainTextResponse("OK")
