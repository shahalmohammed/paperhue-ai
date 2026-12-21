import json
import time
from collections import OrderedDict

from app.assistant.conversation_store import ConversationStore
from app.assistant.service import AssistantService
from app.channels.whatsapp import messages
from app.channels.whatsapp.client import WhatsAppClient
from app.channels.whatsapp.payload import (
    IncomingMessage,
    TextMessage,
    UnsupportedMessage,
    VoiceMessage,
    parse_incoming_messages,
)
from app.channels.whatsapp.signature import verify_signature
from app.core.errors import AppError, to_app_error
from app.core.logging import get_logger, mask_phone
from app.core.types import ChatMessage
from app.voice.base import SpeechToText, TextToSpeech
from app.voice.text import has_link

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
        speech_to_text: SpeechToText | None = None,
        text_to_speech: TextToSpeech | None = None,
        voice_reply_with_text: bool = False,
    ) -> None:
        self._assistant = assistant
        self._speech_to_text = speech_to_text
        self._text_to_speech = text_to_speech
        self._voice_reply_with_text = voice_reply_with_text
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

    @property
    def voice_enabled(self) -> bool:
        return self._speech_to_text is not None and self._text_to_speech is not None

    async def handle_message(self, message: IncomingMessage) -> None:
        """Answers one customer message. Never raises (runs in the background)."""
        log = {"sender": mask_phone(message.sender), "message_id": message.id}
        try:
            await self._client.mark_as_read(message.id)

            if isinstance(message, TextMessage):
                await self._client.send_text(message.sender, await self._answer(message.sender, message.text, log))
            elif isinstance(message, VoiceMessage) and self.voice_enabled:
                await self._answer_voice(message, log)
            else:
                kind = message.type if isinstance(message, UnsupportedMessage) else "audio"
                logger.info("unsupported message type", extra={**log, "type": kind})
                unsupported = messages.UNSUPPORTED_TYPE_WITH_VOICE if self.voice_enabled else messages.UNSUPPORTED_TYPE
                await self._client.send_text(message.sender, unsupported)
        except Exception:
            logger.exception("failed to handle WhatsApp message", extra=log)

    async def _answer(self, sender: str, question: str, log: dict) -> str:
        """Asks the assistant and remembers the exchange. Returns the reply, or a customer-safe error message."""
        self._conversations.append(sender, ChatMessage(role="user", content=question))
        try:
            reply = await self._assistant.reply(self._conversations.get(sender), "whatsapp")
            self._conversations.append(sender, ChatMessage(role="assistant", content=reply))
            return reply
        except Exception as exc:
            self._conversations.pop_last(sender)
            error = to_app_error(exc)
            logger.error(str(error), extra={**log, "code": error.code})
            return error.public_message

    async def _answer_voice(self, message: VoiceMessage, log: dict) -> None:
        assert self._speech_to_text and self._text_to_speech

        audio = await self._client.download_media(message.media_id)
        if audio is None:
            await self._client.send_text(message.sender, messages.VOICE_DOWNLOAD_FAILED)
            return

        started = time.perf_counter()
        try:
            transcript = await self._speech_to_text.transcribe(audio)
        except Exception as exc:
            error = to_app_error(exc)
            logger.warning(str(error), extra={**log, "code": error.code})
            await self._client.send_text(message.sender, error.public_message)
            return
        logger.info(
            "voice note transcribed",
            extra={**log, "language": transcript.language, "ms": round((time.perf_counter() - started) * 1000)},
        )

        reply = await self._answer(message.sender, transcript.text, log)

        media_id = None
        try:
            speech = await self._text_to_speech.synthesize(reply)
            media_id = await self._client.upload_media(speech, "audio/ogg", "reply.ogg")
        except Exception:
            logger.exception("could not create voice reply; sending text instead", extra=log)

        sent_voice = bool(media_id) and await self._client.send_voice_note(message.sender, media_id)
        # Links and emails can't be heard properly, so those replies also come as text.
        if not sent_voice or self._voice_reply_with_text or has_link(reply):
            await self._client.send_text(message.sender, reply)
