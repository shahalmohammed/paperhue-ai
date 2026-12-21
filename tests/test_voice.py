import io
from pathlib import Path

import av
import numpy as np
import pytest

from app.config import Settings
from app.voice.audio import encode_voice_note
from app.voice.base import UnreadableAudioError, VoiceTooLongError
from app.voice.text import choose_language, has_link, is_malayalam, speakable_text
from app.voice.whisper import WhisperSpeechToText


def test_malayalam_detection():
    assert is_malayalam("ഞങ്ങൾ ഇന്ത്യയിലുടനീളം ഷിപ്പ് ചെയ്യുന്നു")
    assert is_malayalam("Delivery 3-5 ദിവസം")
    assert not is_malayalam("Delivery takes 3-5 days")


def test_speakable_text_drops_links_emoji_and_formatting():
    text = "**Free shipping** above Rs 999 🙂\nSee https://paperhue.com/shipping or mail hello@paperhue.com"
    assert speakable_text(text) == "Free shipping above Rs 999\nSee or mail"
    assert has_link(text) and not has_link("no links here")


def test_speakable_text_keeps_malayalam_joiners():
    word = "അവന്‍"  # chillu written with a zero-width joiner
    assert speakable_text(word) == word


def test_unexpected_language_falls_back_to_the_first_allowed():
    assert choose_language("en", ["ml", "en"]) == "en"
    assert choose_language("ml", ["ml", "en"]) == "ml"
    assert choose_language("ta", ["ml", "en"]) == "ml"  # Whisper often hears Malayalam as Tamil


def test_voice_languages_setting_is_comma_separated():
    assert Settings(_env_file=None, voice_languages="EN, ml").voice_languages == ["en", "ml"]


def test_voice_note_is_ogg_opus():
    one_second = (np.sin(np.linspace(0, 440 * 2 * np.pi, 22050)) * 10000).astype(np.int16)
    ogg = encode_voice_note(one_second, 22050)

    assert ogg[:4] == b"OggS"
    with av.open(io.BytesIO(ogg)) as container:
        stream = container.streams.audio[0]
        assert stream.codec_context.name == "opus"
        assert stream.channels == 1
        assert float(container.duration / av.time_base) == pytest.approx(1.0, abs=0.1)


def _stt(max_seconds: int = 120) -> WhisperSpeechToText:
    return WhisperSpeechToText(
        model="unused", detect_model=None, languages=["ml", "en"], download_dir=Path("unused"), max_seconds=max_seconds
    )


def test_long_voice_notes_are_refused_before_loading_models():
    three_seconds = encode_voice_note(np.zeros(22050 * 3, dtype=np.int16), 22050)
    with pytest.raises(VoiceTooLongError) as error:
        _stt(max_seconds=2)._transcribe(three_seconds)
    assert "2 seconds" in error.value.public_message

    with pytest.raises(VoiceTooLongError) as error:
        _stt(max_seconds=120)._transcribe(encode_voice_note(np.zeros(22050 * 121, dtype=np.int16), 22050))
    assert "2 minutes" in error.value.public_message


def test_broken_audio_is_refused():
    with pytest.raises(UnreadableAudioError):
        _stt()._transcribe(b"not audio at all")
