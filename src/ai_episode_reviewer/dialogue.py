"""Partition the original audio clock without estimating individual word times."""

import asyncio
import wave
from dataclasses import dataclass
from io import BytesIO

from .media.audio import RATE
from .media.models import AudioWindow, Media
from .providers import ProviderError, Providers
from .schemas import Clip, Transcript
from .usage import Usage


@dataclass(frozen=True)
class AudioClip:
    bounds: Clip
    wav: bytes


def quiet_boundary(windows: list[AudioWindow], start: int) -> int:
    # Quarter-second windows. Favor 5s and leave at least eight windows for the tail.
    target = start + 20
    candidates = range(start + 15, min(start + 26, len(windows) - 8) + 1)
    return min(
        candidates, key=lambda end: windows[end - 1].rms_dbfs + abs(end - target) * 0.7
    )


def split_audio(media: Media) -> list[AudioClip]:
    """Prefer quieter 250 ms intervals near 5s. Skip effectively silent clips."""
    if media.wav is None:
        return []
    clips = []
    with wave.open(str(media.wav), "rb") as source:
        windows = media.audio_windows
        start = 0
        while start < len(windows):
            end = len(windows)
            if end - start > 28:
                end = quiet_boundary(windows, start)
            part = windows[start:end]
            start = end
            if max(w.peak_dbfs for w in part) < -60:
                continue
            bounds = Clip(start=part[0].start, end=part[-1].end)
            source.setpos(round(bounds.start * RATE))
            buf = BytesIO()
            with wave.open(buf, "wb") as dest:
                dest.setparams(source.getparams())
                dest.writeframes(
                    source.readframes(round(bounds.end * RATE) - source.tell())
                )
            clips.append(AudioClip(bounds, buf.getvalue()))
    return clips


def audio_context(windows: list[AudioWindow]) -> list[float]:
    """Return times of sustained level changes in the entire mix (not isolated voices)."""
    times = []
    for i in range(2, len(windows) - 1):
        a, b, c, d = windows[i - 2 : i + 2]
        if (
            min(c.rms_dbfs, d.rms_dbfs) - max(a.rms_dbfs, b.rms_dbfs) > 16
            or min(a.rms_dbfs, b.rms_dbfs) - max(c.rms_dbfs, d.rms_dbfs) > 16
        ):
            times.append(c.start)
    return times


async def transcribe(
    api: Providers, clips: list[AudioClip], usage: Usage
) -> tuple[list[Transcript], int]:
    if not api.settings.transcription_enabled:
        return [], 0
    # Bound concurrency and stop after a failed batch instead of repeatedly billing failures.
    transcripts = []
    failed = 0

    async def one(clip):
        try:
            return await api.transcribe(clip.wav, clip.bounds, usage)
        except (ProviderError, KeyError, ValueError):
            return None

    for i in range(0, len(clips), 4):
        batch = await asyncio.gather(*(one(c) for c in clips[i : i + 4]))
        failed += batch.count(None)
        transcripts.extend(t for t in batch if t and t.text)
        if all(t is None for t in batch):
            failed += len(clips) - i - len(batch)
            break
    return transcripts, failed
