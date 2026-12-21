from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Model(BaseModel):
    # Meta adds fields over time; ignore unknown ones instead of failing.
    model_config = ConfigDict(extra="ignore")


class _Text(_Model):
    body: str


class _Audio(_Model):
    id: str  # media id, used to download the recording


class _Message(_Model):
    id: str
    sender: str = Field(alias="from")  # "from" is a Python keyword
    type: str
    text: _Text | None = None
    audio: _Audio | None = None


class _Value(_Model):
    messages: list[_Message] = []


class _Change(_Model):
    value: _Value


class _Entry(_Model):
    changes: list[_Change] = []


class WebhookPayload(_Model):
    object: str | None = None
    entry: list[_Entry] = []


@dataclass(frozen=True)
class TextMessage:
    id: str
    sender: str
    text: str


@dataclass(frozen=True)
class VoiceMessage:
    id: str
    sender: str
    media_id: str


@dataclass(frozen=True)
class UnsupportedMessage:
    id: str
    sender: str
    type: str


IncomingMessage = TextMessage | VoiceMessage | UnsupportedMessage


def parse_incoming_messages(payload: object) -> list[IncomingMessage]:
    """Returns every customer message in a webhook payload. Status updates are ignored."""
    try:
        parsed = WebhookPayload.model_validate(payload)
    except ValidationError:
        return []

    messages: list[IncomingMessage] = []
    for entry in parsed.entry:
        for change in entry.changes:
            for m in change.value.messages:
                if m.type == "text" and m.text and m.text.body.strip():
                    messages.append(TextMessage(id=m.id, sender=m.sender, text=m.text.body.strip()))
                elif m.type == "audio" and m.audio:
                    messages.append(VoiceMessage(id=m.id, sender=m.sender, media_id=m.audio.id))
                else:
                    messages.append(UnsupportedMessage(id=m.id, sender=m.sender, type=m.type))
    return messages
