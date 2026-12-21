import io

import av
import numpy as np

VOICE_NOTE_SAMPLE_RATE = 48000  # Opus works at 48 kHz


def encode_voice_note(samples: np.ndarray, sample_rate: int) -> bytes:
    """
    Encodes mono 16-bit PCM samples as OGG/Opus.
    WhatsApp only shows audio as a voice note (with the waveform) in this format.
    """
    output = io.BytesIO()
    with av.open(output, "w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=VOICE_NOTE_SAMPLE_RATE, layout="mono")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=VOICE_NOTE_SAMPLE_RATE)

        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(samples, dtype=np.int16).reshape(1, -1), format="s16", layout="mono"
        )
        frame.sample_rate = sample_rate

        for resampled in (*resampler.resample(frame), *resampler.resample(None)):
            for packet in stream.encode(resampled):
                container.mux(packet)
        for packet in stream.encode(None):  # flush
            container.mux(packet)
    return output.getvalue()
