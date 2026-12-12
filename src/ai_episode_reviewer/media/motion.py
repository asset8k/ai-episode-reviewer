"""Low-resolution measurements between frames of a single shot."""

import cv2
import numpy as np


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Mean local structural similarity on 8-bit luma images."""
    x, y = a.astype(np.float32), b.astype(np.float32)

    def smooth(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    u, v = smooth(x), smooth(y)
    luminance = (2 * u * v + 6.5025) / (u * u + v * v + 6.5025)
    structure = (2 * (smooth(x * y) - u * v) + 58.5225) / (
        smooth(x * x + y * y) - u * u - v * v + 58.5225
    )
    return float(np.clip(np.mean(luminance * structure), -1, 1))


def flow(a: np.ndarray, b: np.ndarray) -> float | None:
    """90th percentile residual displacement after subtracting global translation."""
    pts = cv2.goodFeaturesToTrack(a, maxCorners=60, qualityLevel=0.015, minDistance=5)
    if pts is None or len(pts) < 6:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        a, b, pts, None, winSize=(15, 15), maxLevel=2
    )
    valid = status.ravel().astype(bool)
    if valid.sum() < 6:
        return None
    offsets = (moved - pts)[valid, 0]
    residual = offsets - np.median(offsets, axis=0)
    return float(np.percentile(np.linalg.norm(residual, axis=1), 90) / max(a.shape))


class Motion:
    def __init__(self):
        self.previous = None
        self.time = 0.0
        self.still = 0.0
        self.longest = 0.0
        self.peak = None
        self.peak_time = None

    def update(self, time: float, gray: np.ndarray):
        small = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        delta = time - self.time
        if (
            self.previous is not None
            and delta > 0
            and self.previous.shape == small.shape
        ):
            self.still = (
                self.still + delta if similarity(self.previous, small) >= 0.995 else 0.0
            )
            self.longest = max(self.longest, self.still)
            residual = flow(self.previous, small)
            if residual is not None:
                speed = residual / delta
                if self.peak is None or speed > self.peak:
                    self.peak = speed
                    self.peak_time = time
        self.previous = small
        self.time = time
