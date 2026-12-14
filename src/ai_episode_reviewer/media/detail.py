"""Build chronological evidence while the sampled source images still exist."""

import base64
import json
import subprocess
import sys
from dataclasses import dataclass, field
from importlib.util import find_spec

import cv2
import numpy as np

from ..weights import LANDMARKER, verified
from .models import Keyframe, Media
from .vision import Evidence, Observation


@dataclass(frozen=True)
class Strip:
    times: tuple[float, ...]
    url: str
    movement: str


@dataclass(frozen=True)
class Comparison:
    before: float
    after: float
    kind: str
    url: str
    focus: str = ""


@dataclass
class Details:
    strips: dict[float, Strip] = field(default_factory=dict)
    comparisons: list[Comparison] = field(default_factory=list)
    inserts: dict[float, str] = field(default_factory=dict)
    bursts: dict[float, Strip] = field(default_factory=dict)


def facial_motion(sequences: list[list[Keyframe]]) -> list[str]:
    path = verified(LANDMARKER)
    missing = [""] * len(sequences)
    if not path or not sequences or not find_spec("mediapipe"):
        return missing
    job = {
        "model": str(path),
        "shots": [[str(k.path) for k in row] for row in sequences],
    }
    try:
        # MediaPipe can terminate its host on native initialization failure.
        run = subprocess.run(
            [sys.executable, "-m", "ai_episode_reviewer.media.landmarks"],
            input=json.dumps(job),
            text=True,
            capture_output=True,
            timeout=45,
            check=True,
        )
        results = json.loads(run.stdout)
        if len(results) != len(sequences):
            return missing
        return [
            ""
            if not row
            else "facial movement range (0-1) brow up/down, smile, jaw " + str(row)
            for row in results
        ]
    except (OSError, subprocess.SubprocessError, ValueError):
        return missing


def tile(image: np.ndarray, w: int, h: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(w / width, h / height)
    tw, th = max(1, round(width * scale)), max(1, round(height * scale))
    y, x = (h - th) // 2, (w - tw) // 2
    result = np.zeros((h, w, 3), np.uint8)
    result[y : y + th, x : x + tw] = cv2.resize(
        image, (tw, th), interpolation=cv2.INTER_AREA
    )
    return result


def jpeg(image: np.ndarray) -> str:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("Cannot encode evidence")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def crop(image: np.ndarray, obs: Observation) -> np.ndarray:
    """Pad a single-face crop to include the neck and upper wardrobe."""
    if not obs.face_box:
        return image
    x, y, w, h = obs.face_box
    result = image[max(0, y - h // 3) : y + 2 * h, max(0, x - w // 2) : x + w + w // 2]
    return result if result.size else image


def local_change(left: np.ndarray, right: np.ndarray) -> tuple[float, str]:
    """Prefer a localized prop change to a global exposure shift or camera move."""
    a, b = (
        cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA) for im in (left, right)
    )
    delta = b.astype(np.float32) - a
    residual = np.abs(delta - np.median(delta))
    blocks = residual.reshape(6, 16, 6, 16).mean(axis=(1, 3))
    row, col = np.unravel_index(blocks.argmax(), blocks.shape)
    region = (
        ("upper", "middle", "lower")[row // 2]
        + " "
        + ("left", "center", "right")[col // 2]
    )
    score = float(blocks.max() - np.median(blocks))
    return score, f"inspect {region} for prop or layout changes"


def detail_pairs(
    media: Media, observations: list[Observation], times: set[float]
) -> list[Comparison]:
    by_time = {
        o.timestamp: (s.middle, o)
        for s, o in zip(media.shots, observations, strict=True)
    }
    faces = []
    views = []
    close = []
    for obs in observations:
        if obs.timestamp not in times:
            continue
        for before, kind in (
            (obs.previous_similar_face, "face and wardrobe"),
            (
                obs.detail_reference
                if obs.detail_reference is not None
                else obs.nearby_face,
                "facial detail",
            ),
            (obs.previous_similar_view, "scene and props"),
        ):
            if before not in times or not 0.3 <= obs.timestamp - before <= 40:
                continue
            a, first = by_time[before]
            b, second = by_time[obs.timestamp]
            left, right = cv2.imread(str(a.path)), cv2.imread(str(b.path))
            focus = ""
            if kind == "facial detail":
                if not first.face_box or not second.face_box:
                    continue
                # If this pair is also the closest match, keep the collar
                # in a close shot so deduplication does not hide wardrobe.
                if (
                    before == obs.previous_similar_face
                    and first.framing == second.framing == "close"
                ):
                    left, right = crop(left, first), crop(right, second)
                else:
                    left, right = (
                        face_detail(left, first.face_box),
                        face_detail(right, second.face_box),
                    )
                group = close
                focus = obs.detail_focus
            elif kind == "face and wardrobe":
                if not first.face_box or not second.face_box:
                    continue
                left, right = crop(left, first), crop(right, second)
                group = faces
            else:
                group = views
            pair = np.hstack([tile(im, 384, 512) for im in (left, right)])
            # A pixel difference only selects evidence, never declares a defect.
            l, r = np.hsplit(cv2.cvtColor(pair, cv2.COLOR_BGR2GRAY), 2)
            delta = float(cv2.absdiff(l, r).mean())
            if delta > 2:
                score = delta
                if group is close:
                    # Do not let display padding or extra wardrobe pixels
                    # change the rank of an aligned face comparison.
                    score = obs.detail_score or min(delta / 400, 0.1)
                elif group is views:
                    score, focus = local_change(
                        cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(right, cv2.COLOR_BGR2GRAY),
                    )
                    # Only provide a location when a patch clearly stands out.
                    if score < 12:
                        focus = ""
                elif before == obs.detail_reference:
                    focus = obs.detail_focus
                group.append(
                    (score, Comparison(before, obs.timestamp, kind, jpeg(pair), focus))
                )

    # Give each region a chance. Where two readers select the exact same
    # pair, the larger crop also carries the focused check for the face.
    kept = {}

    def take(group, limit):
        for _, pair in sorted(group, key=lambda item: -item[0]):
            key = pair.before, pair.after
            # Adjacent nearly identical views of the same change should not
            # crowd out other subjects. Keep the highest-ranked comparison.
            if any(a == pair.before and abs(b - pair.after) < 1 for a, b in kept):
                continue
            kept[key] = pair
            limit -= 1
            if not limit:
                break

    take(faces, 7)
    take(close, 8)
    take(views, 5)
    return sorted(kept.values(), key=lambda p: p.after)


def face_detail(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    patch = image[
        max(0, y - h // 8) : y + h + h // 8, max(0, x - w // 8) : x + w + w // 8
    ]
    return patch if patch.size else image


def inserts(media: Media, evidence: Evidence, times: set[float]) -> dict[float, str]:
    """Keep a few detailed object/text views. Edge density only guides sampling."""
    choices = []
    for shot, obs in zip(media.shots, evidence.shots, strict=True):
        if (obs.faces or obs.face_box) and not obs.possible_title:
            continue
        if obs.timestamp not in times or shot.end - shot.start < 0.25:
            continue
        gray = cv2.imread(str(shot.middle.path), cv2.IMREAD_GRAYSCALE)
        edges = cv2.Canny(gray, 60, 150)
        choices.append(
            (
                obs.possible_title,
                cv2.countNonZero(edges) / edges.size,
                obs.timestamp,
                shot.middle.path,
            )
        )
    kept = {}
    for title, score, t, path in sorted(choices, reverse=True):
        if title and len(kept) >= 4:
            continue
        if (title or score > 0.01) and all(abs(t - s) >= 2 for s in kept):
            kept[t] = jpeg(cv2.imread(str(path)))
        if len(kept) == 8:
            break
    return kept


def details(media: Media, evidence: Evidence, times: set[float]) -> Details:
    result = Details()
    if len(times) < 5:
        return result
    if len(times) <= 120 and media.duration_seconds <= 180:
        bursts = sorted(
            (
                (s.middle.timestamp, s.burst)
                for s in media.shots
                if s.burst and s.middle.timestamp in times
            ),
            key=lambda item: -item[1].strength,
        )
        for t, burst in bursts:
            if any(abs(t - other) < 1 for other in result.bursts):
                continue
            url = "data:image/jpeg;base64," + base64.b64encode(
                burst.path.read_bytes()
            ).decode("ascii")
            result.bursts[t] = Strip(tuple(burst.times), url, "")
            if len(result.bursts) == 12:
                break
    sequences = {
        s.middle.timestamp: s.sequence
        for s in media.shots
        if s.middle.timestamp in times and len(s.sequence) > 1
    }
    faces = {
        o.timestamp
        for o in evidence.shots
        if o.face_box and o.framing in {"medium", "close"}
    }
    focus = {t: row for t, row in sequences.items() if t in faces}
    motion = dict(zip(focus, facial_motion(list(focus.values())), strict=True))
    for t, row in sequences.items():
        # Two rows, read left to right. Pad only unused slots.
        cols = 3 if len(row) > 4 else 2
        rows = 1 if len(row) <= cols else 2
        images = [tile(cv2.imread(str(k.path)), 512 // cols, 512 // rows) for k in row]
        images += [np.zeros_like(images[0])] * (rows * cols - len(row))
        board = np.vstack(
            [np.hstack(images[j : j + cols]) for j in range(0, len(images), cols)]
        )
        result.strips[t] = Strip(
            tuple(k.timestamp for k in row), jpeg(board), motion.get(t, "")
        )
    result.comparisons = detail_pairs(media, evidence.shots, times)
    result.inserts = inserts(media, evidence, times)
    return result
