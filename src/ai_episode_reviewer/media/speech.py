"""Local speech and prosody measurements. Mixed music can bias all cues."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..weights import SILERO, verified
from .audio import RATE

STEP = 512  # Silero v6 at 16 kHz
HISTORY = 64


@dataclass(frozen=True)
class Speech:
    seconds: float
    pauses: int
    level_db: float
    pitch_span: float | None  # robust range in semitones


def voice_activity(pcm: np.ndarray) -> np.ndarray | None:
    """Run the streaming Silero graph with fresh state for each episode."""
    path = verified(SILERO)
    if not path:
        return None
    try:
        return _run_vad(pcm, path)
    except Exception as exc:
        # Native ONNX session and inference errors vary across CPU builds.
        if not isinstance(exc, (ImportError, OSError, RuntimeError)) and not type(
            exc
        ).__module__.startswith("onnxruntime."):
            raise
        logging.getLogger(__name__).warning(
            "Speech detection unavailable. Using untrimmed audio windows."
        )
        return None


def _run_vad(pcm: np.ndarray, path: Path) -> np.ndarray:
    import onnxruntime as ort

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    state = np.zeros((2, 1, 128), dtype=np.float32)
    data = np.pad(pcm.astype(np.float32) / 32768, (HISTORY, -len(pcm) % STEP))
    sr = np.array(RATE, dtype=np.int64)
    scores = []
    for start in range(0, len(pcm), STEP):
        packet = data[None, start : start + HISTORY + STEP]
        prob, state = session.run(None, {"input": packet, "sr": sr, "state": state})
        scores.append(float(prob.item()))
    return np.asarray(scores)


def pitch_range(frames: np.ndarray) -> float | None:
    """Estimate voiced pitch variation from normalized periodic peaks, 75–400 Hz."""
    if len(frames) < 6:
        return None
    centered = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=STEP * 2, axis=1)
    ac = np.fft.irfft(abs(spectrum) ** 2, axis=1)[:, :STEP]
    # Exclude DC, aperiodic noise, and the zero-lag peak.
    lag = np.argmax(ac[:, RATE // 400 : RATE // 75 + 1], axis=1) + RATE // 400
    good = ac[np.arange(len(lag)), lag] > 0.45 * ac[:, 0]
    if good.sum() < 6:
        return None
    pitch = 12 * np.log2(RATE / lag[good])
    low, high = np.percentile(pitch, [15, 85])
    return round(float(high - low), 1)


def measure(pcm: np.ndarray, scores: np.ndarray, start: float, end: float) -> Speech:
    lo = round(start * RATE / STEP)
    hi = min(round(end * RATE / STEP), len(pcm) // STEP)
    active = np.flatnonzero(scores[lo:hi] >= 0.5) + lo
    if not len(active):
        return Speech(0, 0, -120, None)
    samples = pcm[: hi * STEP].reshape(-1, STEP)[active].astype(np.float32)
    db = 10 * np.log10(np.maximum(1, np.mean(samples * samples, axis=1)) / 32768**2)
    # Count internal gaps of at least 160 ms. Ignore leading and trailing silence.
    return Speech(
        round(len(active) * STEP / RATE, 3),
        int(np.sum(np.diff(active) >= 6)),
        round(float(np.median(db)), 1),
        pitch_range(samples),
    )
