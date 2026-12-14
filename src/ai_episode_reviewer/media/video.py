from collections import deque
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
from scenedetect import FrameTimecode
from scenedetect.detectors import AdaptiveDetector

from .models import Burst, Keyframe, Shot
from .motion import Motion


@dataclass
class Sample:
    time: float
    frame: av.VideoFrame
    gray: np.ndarray
    thumbnail: np.ndarray


class Transients:
    """Find a local appearance change followed by an immediate reversal.

    Work at the native frame cadence. A cut resets the queue. Only small
    thumbnails are retained, never references to additional full-size frames.
    """

    def __init__(self):
        self.recent = deque(maxlen=5)
        self.best = ()
        self.strength = 0.0

    def add(self, timestamp: float, gray: np.ndarray, thumbnail: np.ndarray):
        self.recent.append(
            (
                timestamp,
                cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA),
                thumbnail,
            )
        )
        if len(self.recent) < 5:
            return
        a, b, c = (self.recent[i][1] for i in (0, 2, 4))
        # Discount persistent changes and scene-wide exposure shifts. A high
        # score is a reason to look closer, never a diagnosis of an artifact.
        excursion = cv2.subtract(
            cv2.min(cv2.absdiff(a, b), cv2.absdiff(b, c)), cv2.absdiff(a, c)
        )
        regions = cv2.blur(excursion, (8, 8))
        score = float(regions.max()) - cv2.mean(regions)[0]
        if score > max(18, self.strength):
            self.best = tuple(self.recent)
            self.strength = score

    def finish(self, folder: Path, index: int, rotation: int) -> Burst | None:
        if not self.best:
            return None
        frames = [np.rot90(img, round(rotation / 90)) for _, _, img in self.best]
        strip = np.hstack(frames)
        if strip.shape[1] > 960:
            strip = cv2.resize(
                strip,
                (960, max(1, round(strip.shape[0] * 960 / strip.shape[1]))),
                interpolation=cv2.INTER_AREA,
            )
        path = folder / f"burst-{index:04d}.jpg"
        if not cv2.imwrite(str(path), strip, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            return None
        return Burst(
            times=[t for t, _, _ in self.best], strength=self.strength, path=path
        )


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
        self.transients = Transients()

    def add(self, sample: Sample):
        self.transients.add(sample.time, sample.gray, sample.thumbnail)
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
            burst=self.transients.finish(folder, index, self.last.frame.rotation),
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
        pending.append(Sample(timestamp, frame, gray, small))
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
