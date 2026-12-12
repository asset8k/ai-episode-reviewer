"""Local, synchronous preprocessing. Call from a worker thread in the web app."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import av

from .audio import extract_audio
from .models import Media
from .video import scan

MAX_BYTES = 256 * 1024 * 1024
MAX_SECONDS = 600
# Restrict uploaded containers to regular video formats and local file access.
CONTAINER_OPTIONS = {
    "protocol_whitelist": "file",
    "format_whitelist": "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
}


def stage(source: Path | BinaryIO, folder: Path) -> Path:
    if isinstance(source, Path):
        if not source.is_file() or not 0 < source.stat().st_size <= MAX_BYTES:
            raise ValueError("Expected a nonempty local video up to 256 MiB")
        return source
    upload = folder / "input.mp4"
    with upload.open("wb") as out:
        while chunk := source.read(1024 * 1024):
            if out.tell() + len(chunk) > MAX_BYTES:
                raise ValueError("Upload exceeds 256 MiB")
            out.write(chunk)
        if not out.tell():
            raise ValueError("Empty upload")
    return upload


@contextmanager
def preprocess(source: Path | BinaryIO) -> Iterator[Media]:
    """Borrow local paths or copy upload streams. Derived files live only inside this scope."""
    with TemporaryDirectory(prefix="episode-") as tmp:
        folder = Path(tmp)
        path = stage(source, folder)
        try:
            media = analyze(path, folder)
        except av.FFmpegError as exc:
            raise ValueError("Could not decode video or audio") from exc
        yield media


def analyze(path: Path, folder: Path) -> Media:
    with av.open(str(path), options=CONTAINER_OPTIONS) as container:
        if not container.streams.video:
            raise ValueError("Missing video track")
        stream = container.streams.video[0]
        codec = stream.cctx
        if codec.width * codec.height > 4096 * 2160:
            raise ValueError("Resolution exceeds 4K")
        codec.thread_count = 3
        codec.thread_type = "AUTO"
        video_codec = codec.name
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        if not 0 < fps <= 120:
            raise ValueError("Unsupported frame rate")
        origin, width, height, count, duration, shots = scan(
            container, folder, fps, MAX_SECONDS
        )
        has_audio = bool(container.streams.audio)
    wav = audio_codec = rate = channels = None
    windows = []
    if has_audio:
        with av.open(str(path), options=CONTAINER_OPTIONS) as audio:
            ctx = audio.streams.audio[0].cctx
            audio_codec, rate, channels = ctx.name, ctx.sample_rate, ctx.channels
            wav = folder / "audio.wav"
            windows = extract_audio(audio, origin, duration, wav)
    return Media(
        source=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=count,
        duration_seconds=duration,
        video_codec=video_codec,
        audio_codec=audio_codec,
        audio_sample_rate=rate,
        audio_channels=channels,
        wav=wav,
        audio_windows=windows,
        shots=shots,
    )
