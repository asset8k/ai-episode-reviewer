from pathlib import Path

from pydantic import Field

from ..schemas import Clip, Schema


class Keyframe(Schema):
    timestamp: float
    path: Path


class Burst(Schema):
    times: list[float]
    strength: float
    path: Path


class Shot(Clip):
    first: Keyframe
    middle: Keyframe
    last: Keyframe
    sequence: list[Keyframe] = Field(default_factory=list)
    burst: Burst | None = None
    # Normalized mean luma and mean absolute frame difference within the shot.
    brightness: float
    motion: float
    still_seconds: float = 0
    peak_residual_speed: float | None = None
    peak_motion_time: float | None = None


class AudioWindow(Clip):
    rms_dbfs: float
    peak_dbfs: float


class Media(Schema):
    source: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    video_codec: str
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    wav: Path | None
    audio_windows: list[AudioWindow]
    shots: list[Shot]
