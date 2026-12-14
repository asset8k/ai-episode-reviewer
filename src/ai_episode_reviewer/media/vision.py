"""Shot evidence. Face vectors stay local to a single call and are never serialized."""

from typing import Literal

import cv2
import numpy as np
from pydantic import PrivateAttr

from ..schemas import Schema
from ..weights import SFACE, YUNET, verified
from .models import Media
from .motion import similarity


class Observation(Schema):
    timestamp: float
    framing: Literal["close", "medium", "wide", "unknown"] = "unknown"
    faces: int | None = None
    face_box: tuple[int, int, int, int] | None = None
    previous_similar_face: float | None = None
    nearby_face: float | None = None
    previous_similar_view: float | None = None
    similar_run_seconds: float | None = None
    repeated_framing: int = 0
    distant_run: int = 0
    face_near_edge: bool = False
    possible_title: bool = False
    detail_reference: float | None = None
    detail_score: float = 0
    detail_focus: str = ""
    _contrast: tuple[float, float] | None = PrivateAttr(default=None)


class Evidence(Schema):
    detectors: list[str]
    shots: list[Observation]


def framing(height: float) -> str:
    # Fraction of picture height occupied by the largest detected face.
    if height >= 0.30:
        return "close"
    if height >= 0.12:
        return "medium"
    return "wide" if height > 0 else "unknown"


def load_models():
    yunet = verified(YUNET)
    sface = verified(SFACE)
    if not yunet:
        return None, None
    detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(sface), "") if sface else None
    return detector, recognizer


def skin_contrast(aligned: np.ndarray) -> tuple[float, float] | None:
    """Measure relative tone around the eyes and sparse highlights on the cheeks.

    SFace places the eyes near (38, 52) and (74, 52) in a 112px aligned
    crop. Exclude the pupils, nose and mouth. Use the surrounding skin as
    an exposure reference and ignore invalid crops with missing borders.
    """
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    skin = np.hstack((gray[56:75, 28:46], gray[56:75, 66:84]))
    if np.count_nonzero(skin) < skin.size * 0.90:
        return None
    eye = float(np.median(skin[:6]))
    cheek = float(np.median(skin[6:]))
    highlights = float(np.percentile(skin, 99) - np.median(skin))
    return (cheek - eye) / max(48, cheek), highlights / max(64, cheek)


def title_candidate(gray: np.ndarray) -> bool:
    """Find a possible line of bright type for higher-resolution inspection."""
    h, w = gray.shape
    if min(h, w) < 24:
        return False
    # A row of many similarly sized glyphs sharing a baseline. This cue
    # is deliberately narrower than general OCR or arbitrary edge density.
    mask = cv2.inRange(gray[h // 3 : 9 * h // 10], 160, 255)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    x, y, width, height, _ = stats.T
    good = (
        (height >= max(5, h * 0.008)) & (height < h * 0.045) & (width <= 1.6 * height)
    )
    if good.sum() < 8:
        return False
    bases = (y + height)[good]
    row = np.bincount(bases)
    band = max(3, h // 220)
    top = int(np.convolve(row, np.ones(band, dtype=int), mode="full").argmax())
    xs = x[good][(bases <= top) & (bases > top - band)]
    return len(xs) >= 8 and np.ptp(xs) > w * 0.25


def face_data(image, detector, recognizer, observation):
    h, w = image.shape[:2]
    scale = min(1, 480 / max(h, w))
    reduced = cv2.resize(
        image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    detector.setInputSize((reduced.shape[1], reduced.shape[0]))
    _, faces = detector.detect(reduced)
    observation.faces = 0 if faces is None else len(faces)
    if not observation.faces:
        return None
    largest = max(faces, key=lambda face: face[2] * face[3]).copy()
    observation.framing = framing(largest[3] / reduced.shape[0])
    if len(faces) == 1:
        observation.face_box = tuple(round(float(v) / scale) for v in largest[:4])
        center = (largest[0] + largest[2] / 2) / reduced.shape[1]
        observation.face_near_edge = bool(abs(center - 0.5) > 0.3)
    # Avoid implying continuity across different members of a group.
    if recognizer is None or len(faces) != 1 or largest[3] < 32:
        return None
    largest[:14] /= scale
    crop = recognizer.alignCrop(image, largest)
    if largest[3] >= 100:
        observation._contrast = skin_contrast(crop)
    vector = recognizer.feature(crop).flatten()
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def compare_faces(obs: Observation, feature: np.ndarray, history: list) -> None:
    """Keep the closest identity match and the clearest local change separately."""
    best = 0.45
    for other, t, contrast in reversed(history):
        gap = obs.timestamp - t
        if gap > 40:
            break
        score = float(feature @ other)
        if score >= best:
            obs.previous_similar_face = t
            best = score
        if gap <= 9 and obs.nearby_face is None and score >= 0.40:
            obs.nearby_face = t
        if not contrast or not obs._contrast or score < 0.48 or gap > 30:
            continue
        shade = abs(obs._contrast[0] - contrast[0]) * 2
        shine = abs(obs._contrast[1] - contrast[1])
        strength = max(shade, shine) * score
        if strength > max(0.12, obs.detail_score):
            obs.detail_reference = t
            obs.detail_score = strength
            obs.detail_focus = (
                "compare under-eye shading and makeup"
                if shade > shine
                else "compare cheek highlights, surface moisture and eye area"
            )
    history.append((feature, obs.timestamp, obs._contrast))
    del history[:-40]
    obs._contrast = None


def observe(media: Media) -> Evidence:
    detector, recognizer = load_models()
    names = ["SSIM", "optical flow"]
    if detector is not None:
        names.append("YuNet")
    if recognizer is not None:
        names.append("SFace")
    observations = []
    history = []
    views = []
    for shot in media.shots:
        image = cv2.imread(str(shot.middle.path))
        if image is None:
            raise ValueError("Missing shot image")
        obs = Observation(timestamp=shot.middle.timestamp)
        if detector is not None:
            feature = face_data(image, detector, recognizer, obs)
            if feature is not None:
                compare_faces(obs, feature, history)
            if obs.framing != "unknown":
                obs.repeated_framing = 1
                if observations and observations[-1].framing == obs.framing:
                    obs.repeated_framing += observations[-1].repeated_framing
        luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        obs.possible_title = title_candidate(luma)
        gray = cv2.resize(luma, (64, 64), interpolation=cv2.INTER_AREA)
        if (
            detector is not None
            and gray.std() > 8
            and obs.framing in {"wide", "unknown"}
        ):
            obs.distant_run = 1 + (observations[-1].distant_run if observations else 0)
        if views and gray.std() > 8:
            matches = [(similarity(gray, other), time) for other, time in views]
            score, when = max(matches)
            if score >= 0.78:
                obs.previous_similar_view = when
            if matches[-1][0] >= 0.87:
                previous = media.shots[len(observations) - 1]
                prior = (
                    observations[-1].similar_run_seconds
                    or previous.end - previous.start
                )
                obs.similar_run_seconds = prior + (shot.end - shot.start)
        views.append((gray, obs.timestamp))
        views = views[-12:]
        observations.append(obs)
    return Evidence(detectors=names, shots=observations)
