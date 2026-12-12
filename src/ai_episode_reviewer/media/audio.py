import math
import wave
from pathlib import Path

import av
import numpy as np

from .models import AudioWindow

RATE = 16_000


def dbfs(value: float) -> float:
    return round(20 * math.log10(max(value / 32768, 1e-6)), 2)


def extract_audio(
    container, origin: float, duration: float, path: Path
) -> list[AudioWindow]:
    """Align mono PCM to the video clock, preserving gaps and trimming pre-roll."""
    samples = np.zeros(round(duration * RATE), dtype="<i2")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    cursor = 0

    def copy(frame):
        nonlocal cursor
        start = round((frame.time - origin) * RATE) if frame.pts is not None else cursor
        cursor = start + frame.samples
        left, right = max(0, start), min(cursor, len(samples))
        if right > left:
            samples[left:right] = frame.to_ndarray().reshape(-1)[
                left - start : right - start
            ]

    for frame in container.decode(audio=0):
        for chunk in resampler.resample(frame):
            copy(chunk)
    for chunk in resampler.resample(None):
        copy(chunk)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())

    windows = []
    for start in range(0, len(samples), RATE // 4):
        data = samples[start : start + RATE // 4].astype(np.float32)
        windows.append(
            AudioWindow(
                start=start / RATE,
                end=min(duration, (start + len(data)) / RATE),
                rms_dbfs=dbfs(math.sqrt(float(np.mean(data * data)))),
                peak_dbfs=dbfs(float(np.max(np.abs(data)))),
            )
        )
    return windows
