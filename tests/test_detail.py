"""Synthetic evidence tests run without weights, a provider key or sample media."""

import asyncio
import base64
import json
import subprocess
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest

from ai_episode_reviewer import dialogue
from ai_episode_reviewer.baseline import Frame
from ai_episode_reviewer.media import detail, speech
from ai_episode_reviewer.media.audio import RATE
from ai_episode_reviewer.media.models import AudioWindow, Keyframe
from ai_episode_reviewer.media.vision import Observation
from ai_episode_reviewer.narrative import Episode, compare_pairs, inspect, plan
from ai_episode_reviewer.schemas import Issue
from ai_episode_reviewer.usage import TERRA, Usage
from ai_episode_reviewer.verification import verify


def test_speech_profiling_measures_pauses_and_pitch():
    def tone(frequency):
        t = np.arange(10 * speech.STEP) / RATE
        return (np.sin(2 * np.pi * t * frequency) * 12000).astype("<i2")

    samples = np.concatenate(
        [tone(150), np.zeros(6 * speech.STEP, dtype="<i2"), tone(300)]
    )
    scores = np.repeat([1.0, 0.0, 1.0], [10, 6, 10])
    m = speech.measure(samples, scores, 0, len(samples) / RATE)
    assert m.pauses == 1 and m.seconds == pytest.approx(0.64)
    assert m.pitch_span == pytest.approx(12, abs=1)
    assert -15 < m.level_db < -9
    assert (
        speech.measure(samples, scores * 0, 0, len(samples) / RATE).pitch_span is None
    )


def test_vad_trims_context_without_moving_the_clock(tmp_path, monkeypatch):
    pcm = np.arange(4 * RATE, dtype="<i2")
    path = tmp_path / "test.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(pcm.tobytes())
    windows = [
        AudioWindow(start=i / 4, end=(i + 1) / 4, rms_dbfs=-20, peak_dbfs=-15)
        for i in range(16)
    ]
    m = SimpleNamespace(wav=path, shots=[], audio_windows=windows)
    scores = np.zeros(125)
    monkeypatch.setattr(dialogue, "voice_activity", lambda _: scores)
    assert not dialogue.split_audio(m, analyze_speech=True)
    scores[50:70] = 1
    (clip,) = dialogue.split_audio(m, analyze_speech=True)
    assert clip.bounds.start == pytest.approx(1.32)
    assert clip.bounds.end == pytest.approx(2.52)
    with wave.open(BytesIO(clip.wav)) as f:
        assert f.readframes(f.getnframes()) == pcm[21120:40320].tobytes()
    monkeypatch.setattr(dialogue, "voice_activity", lambda _: None)
    (original,) = dialogue.split_audio(m, analyze_speech=True)
    assert original.bounds.start == 0 and original.speech is None


def test_landmark_failure_is_local(monkeypatch):
    monkeypatch.setattr(detail, "verified", lambda _: "model.task")
    monkeypatch.setattr(detail, "find_spec", lambda _: True)

    def abort(*args, **kwargs):
        raise subprocess.CalledProcessError(-6, "worker")

    monkeypatch.setattr(detail.subprocess, "run", abort)
    assert detail.facial_motion([[], []]) == ["", ""]


def test_strips_and_pairs_use_time_order_and_real_images(tmp_path, monkeypatch):
    images = []
    for i in range(6):
        path = tmp_path / f"{i}.jpg"
        assert cv2.imwrite(str(path), np.full((160, 90, 3), 25 * i, np.uint8))
        images.append(Keyframe(timestamp=i, path=path))
    samples = [SimpleNamespace(middle=im, sequence=images, burst=None) for im in images]
    observations = [
        Observation(timestamp=i, face_box=(10, 30, 45, 60), framing="close")
        for i in range(6)
    ]
    observations[3].nearby_face = 1.0
    observations[4].previous_similar_face = 0.0
    observations[5].previous_similar_view = 2.0
    monkeypatch.setattr(
        detail, "facial_motion", lambda groups: ["facial-range-test"] * len(groups)
    )
    results = detail.details(
        SimpleNamespace(shots=samples, duration_seconds=6),
        SimpleNamespace(shots=observations),
        set(range(6)),
    )
    strip = results.strips[3]
    assert strip.movement == "facial-range-test" and strip.times == tuple(range(6))
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(strip.url.split(",")[1]), dtype=np.uint8), 1
    )
    assert [
        int(image[y, x, 0]) for y in [128, 384] for x in [85, 255, 425]
    ] == pytest.approx([25 * i for i in range(6)], abs=3)
    assert [(p.before, p.after) for p in results.comparisons] == [
        (1, 3),
        (0, 4),
        (2, 5),
    ]
    assert results.comparisons[0].kind == "facial detail"


def test_motion_is_shown_to_clarity_and_expression_to_story_only():
    frames = [
        Frame(i, "still", "shot" if i % 2 == 0 else "cut boundary") for i in range(10)
    ]
    strips = {
        i: detail.Strip((i, i + 0.15), "tiles", "facial-range-test")
        for i in range(0, 10, 2)
    }
    episode = Episode(10, frames, [], [], [], detail.Details(strips))
    api = SimpleNamespace(openai=AsyncMock(return_value='{"issues":[]}'))
    for step in plan(episode):
        asyncio.run(inspect(api, episode, Usage(), step, "memory", []))
        parts = api.openai.await_args.args[1]
        if step.name in ("Clarity", "Rhythm", "Story"):
            assert step.targets == set(range(0, 10, 2))
        assert any(p.get("image_url") == "tiles" for p in parts) == (
            step.name == "Clarity"
        )
        assert any("facial-range-test" in p.get("text", "") for p in parts) == (
            step.name == "Story"
        )


def test_crop_verifier_sees_both_original_views_and_validates_pair_ids():
    frames = [Frame(i, "still", "shot") for i in range(40)]
    episode = Episode(
        40,
        frames,
        [],
        [],
        [],
        detail.Details(comparisons=[detail.Comparison(1, 32, "face", "comparison")]),
    )
    api = SimpleNamespace(openai=AsyncMock())
    api.openai.return_value = json.dumps(
        {
            "issues": [
                {
                    "pair_id": i,
                    "description": "Change in collar.",
                    "category": "continuity",
                }
                for i in [-1, 0, 1]
            ]
        }
    )
    notes = asyncio.run(compare_pairs(api, episode, Usage()))
    assert api.openai.await_args.args[0] == TERRA
    assert notes == [
        Issue(
            timestamp=32,
            description="Change in collar.",
            category="continuity",
            severity="minor",
        )
    ]
    api.openai.return_value = '{"decisions":[{"note_id":1,"evidence":[1,32],"observation":"Collar.","verdict":"priority"}]}'
    checked = asyncio.run(verify(api, frames, notes, Usage(), detail=episode.detail))
    assert checked.evidence_seconds == [[1, 32]]
    parts = api.openai.await_args.args[1]
    assert any(
        p.get("image_url") == "comparison" and p.get("detail") == "high" for p in parts
    )
    assert any("Frame 1 at" in p.get("text", "") for p in parts)


def test_director_only_accepts_shown_shots_within_budget():
    from decimal import Decimal

    from ai_episode_reviewer.direction import direct
    from ai_episode_reviewer.usage import LUNA

    url = detail.jpeg(np.ones((100, 60, 3), dtype=np.uint8))
    shots = [Frame(i, url, f"shot {i}-{i + 1}s") for i in range(5)]
    api = SimpleNamespace(openai=AsyncMock())
    candidate = {
        "shot": 2,
        "category": "story",
        "note": "The insert cuts the reaction short.",
    }
    api.openai.side_effect = [
        json.dumps(
            {
                "issues": [
                    candidate,
                    dict(candidate, shot=5),
                    dict(candidate, category="audio"),
                ]
            }
        ),
        '{"issues":[]}',
    ]
    assert asyncio.run(direct(api, shots, [], Usage(), Decimal("0.196"))) == ([], False)
    api.openai.assert_not_awaited()
    issues, ok = asyncio.run(direct(api, shots, [], Usage(), Decimal("0.188")))
    assert len(issues) == 1 and issues[0].timestamp == 2 and ok
    for call in api.openai.await_args_list:
        assert call.args[0] == LUNA
        assert sum(p["type"] == "input_image" for p in call.args[1]) == 2


def test_recovered_audio_uses_only_unsent_windows_and_preserves_timestamps(
    tmp_path, monkeypatch
):
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as dest:
        dest.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        dest.writeframes(np.zeros(8 * RATE, dtype="<i2").tobytes())
    windows = [
        AudioWindow(start=i / 4, end=(i + 1) / 4, rms_dbfs=-20, peak_dbfs=-5)
        for i in range(32)
    ]
    media = SimpleNamespace(wav=path, shots=[], audio_windows=windows)
    monkeypatch.setattr(
        dialogue, "voice_activity", lambda pcm: np.r_[np.ones(90), np.zeros(160)]
    )
    uncertain = []
    active = dialogue.split_audio(media, analyze_speech=True, uncertain=uncertain)
    assert len(active) == len(uncertain) == 1
    assert active[0].bounds.end <= uncertain[0].bounds.start
    assert uncertain[0].bounds.end == 8
    assert uncertain[0].speech.seconds == 0


def test_unused_audio_cannot_be_sent_when_disabled():
    from ai_episode_reviewer.narrative import NarrativeReview, second_read

    url = detail.jpeg(np.ones((100, 60, 3), dtype=np.uint8))
    shots = [Frame(i, url) for i in range(6)]
    clips = [dialogue.AudioClip(dialogue.Clip(start=0, end=1), b"test")]
    strips = {0: detail.Strip((0.0, 0.1), url, "")}
    episode = Episode(6, shots, [], [], [], detail.Details(strips), clips)
    api = SimpleNamespace(
        settings=SimpleNamespace(transcription_enabled=False),
        transcribe=AsyncMock(),
        openai=AsyncMock(return_value='{"issues":[]}'),
    )
    review = NarrativeReview(
        duration_seconds=6,
        issues=[],
        transcript_segments=0,
        warnings=[],
        priority_indices=[],
        disputed_indices=[],
        evidence_seconds=[],
    )
    assert asyncio.run(second_read(api, episode, review, Usage())) == review
    api.transcribe.assert_not_awaited()


def test_speech_runtime_failure_falls_back(monkeypatch, caplog):
    def fail(pcm, path):
        raise RuntimeError("private filename")

    monkeypatch.setattr(speech, "verified", lambda _: "weights")
    monkeypatch.setattr(speech, "_run_vad", fail)
    assert speech.voice_activity(np.zeros(speech.STEP)) is None
    assert "untrimmed" in caplog.text and "private filename" not in caplog.text


def test_second_read_preserves_original_evidence_and_only_adds_checked_notes(
    monkeypatch,
):
    from ai_episode_reviewer import narrative
    from ai_episode_reviewer.schemas import Transcript

    frames = [Frame(i, "still", "shot") for i in range(6)]
    clips = [dialogue.AudioClip(dialogue.Clip(start=0, end=1), b"test")]
    episode = Episode(
        6,
        frames,
        [],
        [],
        [],
        detail.Details({0: detail.Strip((0, 0.1), "grid", "")}),
        clips,
    )
    line = Transcript(start=0, end=1, text="Wait!")
    proposed = [
        Issue(timestamp=t, category="story", severity="minor", description=f"Beat {t}")
        for t in [1, 2, 4]
    ]
    initial = narrative.NarrativeReview(
        duration_seconds=6,
        issues=[proposed[-1]],
        transcript_segments=0,
        warnings=[],
        priority_indices=[0],
        disputed_indices=[],
        evidence_seconds=[[4, 5]],
    )
    direct = AsyncMock(return_value=(proposed[:2], True))
    monkeypatch.setattr(narrative, "direct", direct)
    api = SimpleNamespace(
        settings=SimpleNamespace(transcription_enabled=True),
        transcribe=AsyncMock(return_value=line),
        openai=AsyncMock(
            return_value='{"decisions":[{"note_id":2,"evidence":[2],"observation":"Short beat.","verdict":"priority"}]}'
        ),
    )
    result = asyncio.run(narrative.second_read(api, episode, initial, Usage()))
    api.transcribe.assert_awaited_once()
    assert direct.await_args.args[2] == [line]
    assert result.transcript_segments == 1
    assert result.issues == proposed[1:]
    assert result.evidence_seconds == [[2], [4, 5]]
    assert result.priority_indices == [0, 1]
    assert "Omitted 1" in result.warnings[0]


def test_insert_selection_spaces_textured_images_and_skips_faces(tmp_path):
    shots, observations = [], []
    for i in range(24):
        path = tmp_path / f"detail-{i}.jpg"
        texture = np.indices((128, 72)).sum(axis=0) // 8 % 2 * 255
        assert cv2.imwrite(str(path), texture.astype(np.uint8))
        shots.append(
            SimpleNamespace(
                start=i, end=i + 1, middle=Keyframe(timestamp=i + 0.5, path=path)
            )
        )
        observations.append(Observation(timestamp=i + 0.5, faces=int(i == 23)))
    result = detail.inserts(
        SimpleNamespace(shots=shots),
        SimpleNamespace(shots=observations),
        {o.timestamp for o in observations},
    )
    assert len(result) == 8 and 23.5 not in result
    assert min(np.diff(sorted(result))) >= 2
