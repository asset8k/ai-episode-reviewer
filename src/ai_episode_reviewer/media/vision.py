"""Shot evidence. Face vectors stay local to a single call and are never serialized."""

from typing import Literal

import cv2
import numpy as np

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
    repeated_framing: int = 0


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
    # Avoid implying continuity across different members of a group.
    if recognizer is None or len(faces) != 1 or largest[3] < 32:
        return None
    largest[:14] /= scale
    crop = recognizer.alignCrop(image, largest)
    vector = recognizer.feature(crop).flatten()
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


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
                if history:
                    score, when = max(
                        (float(feature @ other), time) for other, time in history
                    )
                    if score >= 0.45:
                        obs.previous_similar_face = when
                    # Keep a recent alternative for profile changes. It only
                    # selects crops for inspection and never asserts identity.
                    for other, t in reversed(history):
                        if obs.timestamp - t > 9:
                            break
                        if float(feature @ other) >= 0.30:
                            obs.nearby_face = t
                            break
                history.append((feature, obs.timestamp))
                history = history[-40:]
            if obs.framing != "unknown":
                obs.repeated_framing = 1
                if observations and observations[-1].framing == obs.framing:
                    obs.repeated_framing += observations[-1].repeated_framing
        gray = cv2.cvtColor(
            cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        if views and gray.std() > 8:
            score, when = max((similarity(gray, other), time) for other, time in views)
            if score >= 0.85:
                obs.previous_similar_view = when
        views.append((gray, obs.timestamp))
        views = views[-5:]
        observations.append(obs)
    return Evidence(detectors=names, shots=observations)
