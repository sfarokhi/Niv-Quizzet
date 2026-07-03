#!/usr/bin/env python3
from __future__ import annotations

import array
import io
import wave
from typing import Any, Iterable


def _float_samples(audio: Any) -> Iterable[float]:
    if hasattr(audio, "reshape"):
        audio = audio.reshape(-1)
    return (float(sample) for sample in audio)


def wav_bytes_from_float32_mono(audio: Any, sample_rate: int) -> bytes:
    pcm16 = array.array("h")
    for sample in _float_samples(audio):
        if sample > 1.0:
            sample = 1.0
        elif sample < -1.0:
            sample = -1.0
        pcm16.append(int(sample * 32767.0))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()
