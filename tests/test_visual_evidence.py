"""Visual evidence selectors use synthetic images and never identify a defect alone."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ai_episode_reviewer.media import detail, vision
from ai_episode_reviewer.media.vision import Observation
from ai_episode_reviewer.visual_review import describe


def face(eye=80, cheek=100, glint=None):
    patch = np.full((112, 112, 3), cheek, np.uint8)
    patch[56:62] = eye
    if glint is not None:
        patch[64:69, 34:39] = glint
    return vision.skin_contrast(patch)


def test_exposure_normalization_and_missing_pixels():
    assert face(64, 80) == pytest.approx(face(120, 150))
    assert face(40)[0] > face()[0]
    assert face(glint=225)[1] > face()[1]
    assert face(0, 0) is None


@pytest.mark.parametrize(
    "changed,region", [(face(40), "under-eye"), (face(glint=220), "highlights")]
)
def test_local_change_compares_older_view_even_when_last_view_unchanged(
    changed, region
):
    history = []
    for t, values in [(0, changed), (1, face()), (3, face())]:
        obs = Observation(timestamp=t)
        obs._contrast = values
        vector = np.array([0.8, 0.6]) if t == 0 else np.array([1.0, 0.0])
        vision.compare_faces(obs, vector, history)
    assert obs.previous_similar_face == 1 and obs.detail_reference == 0
    assert region in obs.detail_focus
    assert obs._contrast is None and "_contrast" not in obs.model_dump()


def test_unrelated_or_distant_appearances_do_not_generate_a_pair():
    obs = Observation(timestamp=50)
    obs._contrast = face()
    history = [(np.array([1, 0]), 0, face(32)), (np.array([0, 1]), 49, face(32))]
    vision.compare_faces(obs, np.array([1, 0]), history)
    assert obs.previous_similar_face is obs.nearby_face is obs.detail_reference is None


def test_localized_difference_outranks_exposure_change():
    base = np.full((96, 96), 40, np.uint8)
    shifted = base + 70
    assert detail.local_change(base, shifted)[0] == 0
    shifted[64:80, 0:16] += 50
    score, focus = detail.local_change(base, shifted)
    assert score == pytest.approx(50)
    assert "lower left" in focus


def test_focus_survives_crop_deduplication_and_cap(tmp_path):
    shots = []
    notes = []
    for i in range(24):
        path = tmp_path / f"shot-{i}.png"
        assert cv2.imwrite(str(path), np.full((160, 100, 3), i * 10, np.uint8))
        shots.append(SimpleNamespace(middle=SimpleNamespace(path=path)))
        notes.append(
            Observation(
                timestamp=i,
                face_box=(15, 30, 70, 90),
                previous_similar_face=i - 1 if i else None,
                detail_reference=i - 1 if i else None,
                detail_focus="check skin",
                previous_similar_view=i - 2 if i > 1 else None,
            )
        )
    pairs = detail.detail_pairs(SimpleNamespace(shots=shots), notes, set(range(24)))
    assert len({(p.before, p.after) for p in pairs}) == len(pairs) <= 20
    assert all(p.focus == "check skin" for p in pairs if p.after - p.before == 1)
    assert any(p.kind == "facial detail" for p in pairs)


def test_local_rank_survives_global_exposure_changes(tmp_path):
    shots = []
    notes = []
    for i in range(10):
        path = tmp_path / f"contrast-{i}.png"
        value = 55 if i == 1 else (200 if i else 50)
        assert cv2.imwrite(str(path), np.full((120, 80, 3), value, np.uint8))
        shots.append(SimpleNamespace(middle=SimpleNamespace(path=path)))
        notes.append(
            Observation(
                timestamp=i,
                face_box=(10, 20, 60, 80),
                detail_reference=0 if i else None,
                detail_score=0.31 if i == 1 else 0.30,
            )
        )
    pairs = detail.detail_pairs(SimpleNamespace(shots=shots), notes, set(range(10)))
    assert len(pairs) == 8
    assert any(p.after == 1 for p in pairs)


def test_possible_title_gets_an_insert_even_with_faces(tmp_path):
    gray = np.zeros((480, 270), np.uint8)
    assert not vision.title_candidate(gray)
    for i in range(12):
        gray[310:322, 35 + i * 15 : 42 + i * 15] = 215
    assert vision.title_candidate(gray)
    path = tmp_path / "title.png"
    assert cv2.imwrite(str(path), gray)
    shot = SimpleNamespace(
        start=0,
        end=1,
        middle=SimpleNamespace(path=path),
        still_seconds=0,
        peak_residual_speed=0,
    )
    obs = Observation(
        timestamp=0.5, faces=2, framing="wide", distant_run=3, possible_title=True
    )
    inserts = detail.inserts(
        SimpleNamespace(shots=[shot]), SimpleNamespace(shots=[obs]), {0.5}
    )
    assert set(inserts) == {0.5}
    text = describe(shot, obs)
    assert "possible title" in text and "3 shots" in text


def test_distant_runs_need_detections_and_break_on_black_or_a_large_face(
    tmp_path, monkeypatch
):
    shots = []
    for i in range(6):
        image = np.zeros((96, 64, 3), np.uint8)
        if i != 2:
            image[32:] = 175
        path = tmp_path / f"run-{i}.png"
        assert cv2.imwrite(str(path), image)
        shots.append(
            SimpleNamespace(
                start=i, end=i + 1, middle=SimpleNamespace(path=path, timestamp=i)
            )
        )
    media = SimpleNamespace(shots=shots)
    monkeypatch.setattr(vision, "load_models", lambda: (None, None))
    detected = vision.observe(media).shots
    assert all(o.distant_run == 0 for o in detected)
    assert [o.similar_run_seconds for o in detected] == [None, 2, None, None, 2, 3]

    def detect(image, detector, recognizer, obs):
        obs.framing = "close" if obs.timestamp == 4 else "wide"
        obs.faces = 1

    monkeypatch.setattr(vision, "load_models", lambda: (object(), None))
    monkeypatch.setattr(vision, "face_data", detect)
    assert [o.distant_run for o in vision.observe(media).shots] == [1, 2, 0, 1, 0, 1]
