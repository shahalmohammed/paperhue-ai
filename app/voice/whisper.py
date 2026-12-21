"""
Speech-to-text with faster-whisper, running on this machine.

Two models:
  - `model`         writes the words (large-v3-turbo is the smallest that writes Malayalam well)
  - `detect_model`  only decides the language; a small model does this ~5x faster
Models are downloaded into `download_dir` on first use.
"""

import asyncio
import io
import threading
from pathlib import Path

from app.core.logging import get_logger
from app.voice.base import NoSpeechError, Transcript, UnreadableAudioError, VoiceTooLongError
from app.voice.text import choose_language

logger = get_logger(__name__)

SAMPLE_RATE = 16000  # what Whisper expects


class WhisperSpeechToText:
    def __init__(
        self,
        *,
        model: str,
        detect_model: str | None,
        languages: list[str],
        download_dir: Path,
        max_seconds: int,
    ) -> None:
        self._model_name = model
        self._detect_model_name = detect_model or model
        self._languages = languages
        self._download_dir = download_dir
        self._max_seconds = max_seconds
        self._models: tuple | None = None
        self._load_lock = threading.Lock()
        self._busy = asyncio.Lock()  # one transcription at a time; they are CPU-heavy

    async def warm_up(self) -> None:
        await asyncio.to_thread(self._load)

    async def transcribe(self, audio: bytes) -> Transcript:
        async with self._busy:
            return await asyncio.to_thread(self._transcribe, audio)

    def _load(self) -> tuple:
        with self._load_lock:
            if self._models is None:
                from faster_whisper import WhisperModel

                def load(name: str) -> "WhisperModel":
                    logger.info("loading speech-to-text model (downloads on first use)", extra={"model": name})
                    return WhisperModel(name, device="cpu", compute_type="int8", download_root=str(self._download_dir))

                model = load(self._model_name)
                detector = model if self._detect_model_name == self._model_name else load(self._detect_model_name)
                self._models = (model, detector)
            return self._models

    def _transcribe(self, audio: bytes) -> Transcript:
        from faster_whisper.audio import decode_audio

        try:
            samples = decode_audio(io.BytesIO(audio), sampling_rate=SAMPLE_RATE)
        except Exception as exc:
            raise UnreadableAudioError(f"cannot decode audio: {exc!r}") from exc

        seconds = len(samples) / SAMPLE_RATE
        if seconds > self._max_seconds:
            minutes, rest = divmod(self._max_seconds, 60)
            limit = f"{minutes} minute{'s' if minutes > 1 else ''}" if minutes and not rest else f"{self._max_seconds} seconds"
            raise VoiceTooLongError(
                f"voice note is {seconds:.0f}s (max {self._max_seconds}s)",
                public_message=f"That voice note is a bit long for me. Please keep it under {limit} or type your question.",
            )

        model, detector = self._load()
        language = self._languages[0]
        if len(self._languages) > 1:
            detected, _, _ = detector.detect_language(samples)
            language = choose_language(detected, self._languages)

        segments, _ = model.transcribe(samples, language=language, beam_size=5, vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not text:
            raise NoSpeechError("no speech found in voice note")
        return Transcript(text=text, language=language)
