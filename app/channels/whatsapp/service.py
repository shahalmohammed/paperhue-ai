"""
WhatsApp use cases: webhook verification, reading incoming messages,
and answering each customer.

Flow per message:
    verify signature -> parse payload -> skip duplicates ->
    (background) mark read -> ask assistant -> send reply
"""

import json
from collections import OrderedDict

from app.assistant.conversation_store import ConversationStore
from app.assistant.service import AssistantService
from app.channels.whatsapp import messages
from app.channels.whatsapp.client import WhatsAppClient
from app.channels.whatsapp.payload import IncomingMessage, TextMessage, parse_incoming_messages
from app.channels.whatsapp.signature import verify_signature
from app.core.errors import AppError, to_app_error
from app.core.logging import get_logger, mask_phone
from app.core.types import ChatMessage

logger = get_logger(__name__)


class InvalidSignatureError(AppError):
    status_code = 401
    code = "INVALID_SIGNATURE"
    public_message = "Invalid signature"


class InvalidPayloadError(AppError):
    status_code = 400
    code = "INVALID_PAYLOAD"
    public_message = "Bad request"


class _RecentIds:
    """Remembers recent message ids, because Meta may deliver a message more than once."""

    def __init__(self, capacity: int = 5000) -> None:
        self._ids: OrderedDict[str, None] = OrderedDict()
        self._capacity = capacity

    def add(self, message_id: str) -> bool:
        """Returns True the first time an id is seen."""
        if message_id in self._ids:
            return False
        self._ids[message_id] = None
        if len(self._ids) > self._capacity:
            self._ids.popitem(last=False)
        return True


class WhatsAppService:
    def __init__(
        self,
        *,
        assistant: AssistantService,
        client: WhatsAppClient,
        conversations: ConversationStore,
        verify_token: str,
        app_secret: str | None,
    ) -> None:
        self._assistant = assistant
        self._client = client
        self._conversations = conversations
        self._verify_token = verify_token
        self._app_secret = app_secret
        self._seen = _RecentIds()
        if not app_secret:
            logger.warning("WHATSAPP_APP_SECRET not set: webhook signatures are NOT checked. Set it before going live.")

    def verify_webhook(self, mode: str | None, token: str | None, challenge: str | None) -> str | None:
        """Meta's one-time webhook check. Returns the challenge to echo back, or None."""
        if mode == "subscribe" and token == self._verify_token and challenge:
            logger.info("webhook verified")
            return challenge
        return None

    def accept(self, raw_body: bytes, signature: str | None) -> list[IncomingMessage]:
        """Validates a webhook call and returns the NEW messages that need answering."""
        if self._app_secret and not verify_signature(raw_body, signature, self._app_secret):
            raise InvalidSignatureError("rejected webhook with invalid signature")
        try:
            payload = json.loads(raw_body)
        except ValueError as exc:
            raise InvalidPayloadError("webhook body is not JSON") from exc
        return [m for m in parse_incoming_messages(payload) if self._seen.add(m.id)]

    async def handle_message(self, message: IncomingMessage) -> None:
        """Answers one customer message. Never raises (runs in the background)."""
        log = {"sender": mask_phone(message.sender), "message_id": message.id}
        try:
            await self._client.mark_as_read(message.id)

            if not isinstance(message, TextMessage):
                logger.info("unsupported message type", extra={**log, "type": message.type})
                await self._client.send_text(message.sender, messages.UNSUPPORTED_TYPE)
                return

            self._conversations.append(message.sender, ChatMessage(role="user", content=message.text))
            try:
                reply = await self._assistant.reply(self._conversations.get(message.sender), "whatsapp")
                self._conversations.append(message.sender, ChatMessage(role="assistant", content=reply))
            except Exception as exc:
                self._conversations.pop_last(message.sender)
                error = to_app_error(exc)
                logger.error(str(error), extra={**log, "code": error.code})
                reply = error.public_message

            await self._client.send_text(message.sender, reply)
        except Exception:
            logger.exception("failed to handle WhatsApp message", extra=log)
