from collections import deque
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
from scenedetect import FrameTimecode
from scenedetect.detectors import AdaptiveDetector

from .models import Keyframe, Shot
from .motion import Motion


@dataclass
class Sample:
    time: float
    frame: av.VideoFrame
    gray: np.ndarray


def resize(frame: av.VideoFrame, edge: int) -> np.ndarray:
    scale = min(1, edge / max(frame.width, frame.height))
    return frame.to_ndarray(
        width=max(1, round(frame.width * scale)),
        height=max(1, round(frame.height * scale)),
        format="bgr24",
    )


def encode(sample: Sample) -> bytes:
    image = resize(sample.frame, 960)
    if sample.frame.rotation:
        image = np.rot90(image, round(sample.frame.rotation / 90))
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Unable to encode keyframe")
    return buf.tobytes()


class ShotBuilder:
    """Retain only compressed midpoint candidates and the most recent frame."""

    def __init__(self):
        self.samples: list[tuple[float, bytes]] = []
        self.last: Sample | None = None
        self.luma = self.diff = 0.0
        self.count = 0
        self.motion = Motion()

    def add(self, sample: Sample):
        if not self.samples or sample.time - self.samples[-1][0] >= 0.20:
            self.motion.update(sample.time, sample.gray)
            self.samples.append((sample.time, encode(sample)))
        self.luma += cv2.mean(sample.gray)[0]
        if self.last:
            self.diff += cv2.mean(cv2.absdiff(self.last.gray, sample.gray))[0]
        self.last = sample
        self.count += 1

    def finish(self, folder: Path, index: int, end: float) -> Shot:
        assert self.last is not None
        if self.last.time != self.samples[-1][0]:
            self.samples.append((self.last.time, encode(self.last)))
        start = self.samples[0][0]
        mid = min(
            range(len(self.samples)),
            key=lambda i: abs(self.samples[i][0] - (start + end) / 2),
        )

        def save(i):
            timestamp, data = self.samples[i]
            path = folder / f"shot-{index:04d}-{i}.jpg"
            if not path.exists():
                path.write_bytes(data)
            return Keyframe(timestamp=timestamp, path=path)

        # Keep a compact burst around local motion, plus the beginning and end
        # of the shot. All samples refer to real frames on the source clock.
        last = len(self.samples) - 1
        peak = self.motion.peak_time
        center = (
            min(range(last + 1), key=lambda i: abs(self.samples[i][0] - peak))
            if peak is not None and (self.motion.peak or 0) > 0.12
            else mid
        )
        indices = {0, mid, last, max(0, center - 1), center, min(last, center + 1)}
        return Shot(
            start=start,
            end=end,
            first=save(0),
            middle=save(mid),
            last=save(len(self.samples) - 1),
            sequence=[save(i) for i in sorted(indices)],
            still_seconds=self.motion.longest,
            peak_residual_speed=self.motion.peak,
            peak_motion_time=self.motion.peak_time,
            brightness=self.luma / (255 * self.count),
            motion=self.diff / (255 * max(1, self.count - 1)),
        )


def scan(container, folder: Path, fps: float, max_seconds: float):
    detector = AdaptiveDetector(
        min_scene_len=max(2, round(fps * 0.15)), min_content_val=12
    )
    shots = []
    builder = ShotBuilder()
    pending = deque()
    origin = None
    previous = None
    count = 0
    for frame in container.decode(video=0):
        if frame.pts is None:
            raise ValueError("Missing video timestamps")
        if origin is None:
            origin = frame.time
            width, height = frame.width, frame.height
            if frame.rotation % 180:
                width, height = height, width
        timestamp = frame.time - origin
        if timestamp >= max_seconds:
            raise ValueError("Video exceeds processing duration limit")
        if previous is not None and timestamp <= previous:
            raise ValueError("Non-increasing video timestamps")
        previous = timestamp
        small = resize(frame, 240)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        pending.append(Sample(timestamp, frame, gray))
        cuts = detector.process_frame(FrameTimecode(count, fps=fps), small)
        count += 1
        # AdaptiveDetector emits a cut two frames after the first frame of the new shot.
        if len(pending) > detector.event_buffer_length:
            sample = pending.popleft()
            if cuts:
                shots.append(builder.finish(folder, len(shots), sample.time))
                builder = ShotBuilder()
            builder.add(sample)
    if not count:
        raise ValueError("No decodable frames")
    for sample in pending:
        builder.add(sample)
    last = pending[-1].frame
    duration = previous + (
        float(last.duration * last.time_base) if last.duration else 1 / fps
    )
    if duration > max_seconds + 0.001:
        raise ValueError("Video exceeds processing duration limit")
    shots.append(builder.finish(folder, len(shots), duration))
    return origin, width, height, count, duration, shots
