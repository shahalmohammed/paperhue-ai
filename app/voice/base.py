from dataclasses import dataclass
from typing import Protocol

from app.core.errors import AppError


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str  # e.g. "ml", "en"


class SpeechToText(Protocol):
    async def warm_up(self) -> None:
        """Loads (and downloads, the first time) the models so the first voice note isn't slow."""
        ...

    async def transcribe(self, audio: bytes) -> Transcript:
        """Turns a voice note (any common audio format) into text."""
        ...


class TextToSpeech(Protocol):
    async def warm_up(self) -> None:
        ...

    async def synthesize(self, text: str) -> bytes:
        """Speaks the text. Returns an OGG/Opus file (what WhatsApp shows as a voice note)."""
        ...


class UnreadableAudioError(AppError):
    status_code = 400
    code = "UNREADABLE_AUDIO"
    public_message = "Sorry, I couldn't play that voice note. Please try again or type your question."


class NoSpeechError(AppError):
    status_code = 400
    code = "NO_SPEECH"
    public_message = "Sorry, I couldn't hear anything in that voice note. Please try again or type your question."


class VoiceTooLongError(AppError):
    status_code = 400
    code = "VOICE_TOO_LONG"
    public_message = "That voice note is a bit long for me. Please send a shorter one or type your question."
