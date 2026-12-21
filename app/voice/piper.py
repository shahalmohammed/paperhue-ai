import asyncio
import threading
from pathlib import Path

import numpy as np

from app.core.logging import get_logger
from app.voice.audio import encode_voice_note
from app.voice.text import is_malayalam, speakable_text

logger = get_logger(__name__)

SENTENCE_PAUSE_SECONDS = 0.3


class PiperTextToSpeech:
    def __init__(self, *, malayalam_voice: str, english_voice: str, download_dir: Path) -> None:
        self._voice_names = {"ml": malayalam_voice, "en": english_voice}
        self._download_dir = download_dir
        self._voices: dict = {}
        self._load_lock = threading.Lock()

    async def warm_up(self) -> None:
        for language in self._voice_names:
            await asyncio.to_thread(self._load, language)

    async def synthesize(self, text: str) -> bytes:
        speech = speakable_text(text)
        if not speech:
            raise ValueError("nothing to say")
        return await asyncio.to_thread(self._synthesize, speech, "ml" if is_malayalam(speech) else "en")

    def _load(self, language: str):
        with self._load_lock:
            if language not in self._voices:
                from piper import PiperVoice
                from piper.download_voices import download_voice

                name = self._voice_names[language]
                model_path = self._download_dir / f"{name}.onnx"
                if not model_path.exists():
                    logger.info("downloading voice", extra={"voice": name})
                    self._download_dir.mkdir(parents=True, exist_ok=True)
                    download_voice(name, self._download_dir)
                self._voices[language] = PiperVoice.load(model_path)
            return self._voices[language]

    def _synthesize(self, text: str, language: str) -> bytes:
        chunks = list(self._load(language).synthesize(text))  # one chunk per sentence
        sample_rate = chunks[0].sample_rate
        pause = np.zeros(int(sample_rate * SENTENCE_PAUSE_SECONDS), dtype=np.int16)
        parts = [part for chunk in chunks for part in (chunk.audio_int16_array, pause)]
        return encode_voice_note(np.concatenate(parts), sample_rate)
