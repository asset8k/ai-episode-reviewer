"""Build a time-ordered visual review request within the baseline image budget."""

import base64

import cv2
import numpy as np

from .baseline import MAX_FRAMES, Frame
from .media.models import Media, Shot
from .media.vision import Evidence, Observation


def describe(shot: Shot, obs: Observation) -> str:
    facts = [f"shot {shot.start:.2f}-{shot.end:.2f}s"]
    if obs.framing != "unknown":
        facts.append(f"{obs.framing} framing, {obs.faces} visible face(s)")
    if obs.face_near_edge:
        facts.append("face near side edge")
    if obs.distant_run >= 2:
        facts.append(f"{obs.distant_run} shots without a large detected face")
    if obs.possible_title:
        facts.append("possible title or caption")
    if obs.previous_similar_face is not None:
        facts.append(f"compare face with {obs.previous_similar_face:.2f}s")
    if obs.detail_reference is not None:
        facts.append(f"{obs.detail_focus} with {obs.detail_reference:.2f}s")
    if obs.similar_run_seconds is not None:
        facts.append(
            f"similar to preceding view, {obs.similar_run_seconds:.2f}s combined"
        )
    elif obs.previous_similar_view is not None:
        facts.append(f"similar view at {obs.previous_similar_view:.2f}s")
    if obs.repeated_framing >= 3:
        facts.append(f"{obs.repeated_framing} similar shot sizes in succession")
    if shot.still_seconds >= 1:
        facts.append(f"nearly static for {shot.still_seconds:.1f}s")
    if (shot.peak_residual_speed or 0) > 0.45:
        facts.append(f"rapid local motion near {shot.peak_motion_time:.2f}s")
    return ", ".join(facts)


def select_frames(media: Media, evidence: Evidence) -> list[Frame]:
    # Cover the entire cut first. Use spare capacity for matched boundary pairs.
    shots = media.shots
    indices = np.linspace(0, len(shots) - 1, min(len(shots), MAX_FRAMES), dtype=int)
    chosen = {
        shots[i].middle.timestamp: (
            shots[i].middle,
            describe(shots[i], evidence.shots[i]),
        )
        for i in indices
    }

    def priority(i):
        left, right = shots[i - 1], shots[i]
        return (
            abs(left.brightness - right.brightness)
            + min(left.peak_residual_speed or 0, 1)
            + min(right.peak_residual_speed or 0, 1)
        )

    for i in sorted(range(1, len(shots)), key=priority, reverse=True):
        if len(chosen) + 2 > MAX_FRAMES:
            break
        for image in (shots[i - 1].last, shots[i].first):
            chosen.setdefault(image.timestamp, (image, "cut boundary"))
    frames = []
    for time, (keyframe, context) in sorted(chosen.items()):
        image = cv2.imread(str(keyframe.path))
        scale = min(1, 512 / max(image.shape[:2]))
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Failed to encode review image")
        frames.append(
            Frame(
                time,
                "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"),
                context,
            )
        )
    return frames
