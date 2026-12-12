import asyncio
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ai_episode_reviewer.baseline import Frame
from ai_episode_reviewer.consolidation import Resolution, consolidate
from ai_episode_reviewer.dialogue import (
    AudioClip,
    audio_context,
    split_audio,
    transcribe,
)
from ai_episode_reviewer.media.audio import RATE
from ai_episode_reviewer.media.models import AudioWindow
from ai_episode_reviewer.narrative import (
    Episode,
    Finding,
    Findings,
    Memory,
    analyze_episode,
    content,
    plan,
    windows,
)
from ai_episode_reviewer.providers import ProviderError
from ai_episode_reviewer.schemas import Clip, Issue, Transcript
from ai_episode_reviewer.usage import LUNA, TERRA, Usage


def test_audio_clips_preserve_clock_and_pcm(tmp_path):
    path = tmp_path / "speech.wav"
    pcm = b"".join(bytes([i, 0]) * (RATE // 4) for i in range(48))
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(pcm)
    levels = [-15] * 48
    levels[16:18] = [-80] * 2
    samples = [
        AudioWindow(start=i / 4, end=(i + 1) / 4, rms_dbfs=x, peak_dbfs=x)
        for i, x in enumerate(levels)
    ]
    media = SimpleNamespace(wav=path, audio_windows=samples, shots=[])
    clips = split_audio(media)
    assert clips[0].bounds == Clip(start=0, end=4.25)
    assert audio_context(samples) == [4, 4.5]
    reconstructed = bytearray()
    for clip in clips:
        with wave.open(BytesIO(clip.wav)) as file:
            assert len(reconstructed) == clip.bounds.start * RATE * 2
            assert file.getnframes() == (clip.bounds.end - clip.bounds.start) * RATE
            reconstructed.extend(file.readframes(file.getnframes()))
    assert reconstructed == pcm
    for w in samples:
        w.peak_dbfs = -90
    assert not split_audio(media)
    media.wav = None
    assert not split_audio(media)


def fake():
    return SimpleNamespace(
        settings=SimpleNamespace(transcription_enabled=True),
        transcribe=AsyncMock(),
        openai=AsyncMock(),
    )


def test_transcription_partial_and_stop_on_outage():
    api = fake()
    clips = [AudioClip(Clip(start=i, end=i + 1), b"wav") for i in range(10)]
    line = Transcript(start=1, end=2, text="Wait!")
    api.transcribe.side_effect = [
        ProviderError(),
        line,
        ProviderError(),
        ProviderError(),
    ] + [ProviderError()] * 4
    lines, failed = asyncio.run(transcribe(api, clips, Usage()))
    assert lines == [line] and failed == 9
    assert api.transcribe.await_count == 8


def episode():
    return Episode(24, [Frame(t, "image") for t in (1, 10, 11, 20)], [], [], [0, 11])


def response(*ids):
    return Findings(
        issues=[
            Finding(
                frame_id=i,
                category="audio" if i == 0 else "story",
                description=f"Check shot {i}",
                critical=False,
            )
            for i in ids
        ],
    ).model_dump_json()


def test_window_ownership_and_disabled_dialogue():
    api = fake()
    api.settings.transcription_enabled = False
    video = episode()
    video.dialogue.append(AudioClip(Clip(start=0, end=2), b"wav"))
    assert windows(video) == [Clip(start=0, end=11), Clip(start=11, end=24)]
    summary = Memory(
        premise="A getaway", characters=[], beats=[], unresolved_questions=[]
    )
    api.openai.side_effect = [
        summary.model_dump_json(),
        response(),
        response(0, 1, 2),
        response(3, 2, 1, -1, 45),
        response(),
        response(),
        Resolution(duplicates=[], priority=[1, 2]).model_dump_json(),
        ProviderError(),
    ]
    result = asyncio.run(analyze_episode(api, video, Usage()))
    assert result.warnings and result.transcript_segments == 0
    assert [i.timestamp for i in result.issues] == [10, 11, 20]
    assert result.evidence_seconds == [[], [], []] and not result.priority_indices
    assert any("unchecked" in warning for warning in result.warnings)
    api.transcribe.assert_not_awaited()
    for call in api.openai.await_args_list[1:4]:
        parts = call.args[1]
        assert "A getaway" in parts[0]["text"]
        assert any("Frame 1 at" in p.get("text", "") for p in parts)
        assert any("Frame 2 at" in p.get("text", "") for p in parts)


def test_partial_coverage_and_no_false_all_clear():
    api = fake()
    api.openai.side_effect = [
        "invalid",
        response(),
        ProviderError(),
        response(2),
        response(),
        response(),
        ProviderError(),
    ]
    result = asyncio.run(analyze_episode(api, episode(), Usage()))
    assert result.issues[0].timestamp == 11
    assert any("summary unavailable" in w for w in result.warnings)
    assert any("0.0–11.0s" in w for w in result.warnings)
    api.openai.side_effect = ProviderError()
    with pytest.raises(ProviderError, match="No review windows"):
        asyncio.run(analyze_episode(api, episode(), Usage()))


def test_terra_budget_and_disjoint_ownership():
    video = Episode(
        120,
        [
            Frame(i, "image", "cut boundary" if i % 5 == 0 else "shot")
            for i in range(120)
        ],
        [],
        [],
        [],
    )
    checks = plan(video)
    story = [check for check in checks if check.name == "Story"]
    assert len(story) == 3
    assert all(c.model == TERRA and len(c.frames) <= 36 for c in story)
    for name in ("Story", "Rhythm", "Continuity", "Visual defects"):
        assigned = [i for c in checks if c.name == name for i in c.targets]
        assert sorted(assigned) == [
            i for i in range(120) if name != "Story" or i % 5 != 0
        ]
    video.frames[0] = Frame(0, "image", "shot")
    assert all(c.model == LUNA for c in plan(video))
    video.duration = 181
    video.frames = video.frames[:4]
    assert all(c.model == LUNA for c in plan(video))


def test_line_placed_once_at_nearest_image():
    frames = list(enumerate(episode().frames))
    line = Transcript(start=9.1, end=11.5, text="Hello!")
    parts = content("Review", frames, [line])
    labels = [p["text"] for p in parts if "Hello!" in p.get("text", "")]
    assert len(labels) == 1 and labels[0].startswith("Frame 1 ")
    assert "9.10-11.50s" in labels[0]


def test_silence_and_cuts_influence_alignment():
    from ai_episode_reviewer.dialogue import quiet_boundary

    samples = [
        AudioWindow(start=i / 4, end=(i + 1) / 4, rms_dbfs=-15, peak_dbfs=-1)
        for i in range(36)
    ]
    assert quiet_boundary(samples, 0, set()) == 14
    assert quiet_boundary(samples, 0, {12}) == 12
    samples[16].rms_dbfs = -70
    assert quiet_boundary(samples, 0, {12}) == 17


def test_consolidation_only_selects_original_notes():
    api = fake()
    notes = [
        Issue(timestamp=3, category="story", severity="minor", description=description)
        for description in (
            "Reveal the stolen wallet",
            "Show the stolen wallet",
            "Hold on the victim's reaction",
        )
    ]
    api.openai.return_value = Resolution(duplicates=[2], priority=[3]).model_dump_json()
    kept, indices, ok = asyncio.run(consolidate(api, notes, Usage()))
    assert ok and indices == [1] and kept == [notes[0], notes[2]]
    for invalid in ([1, 2, 3], [0], [4]):
        api.openai.return_value = Resolution(
            duplicates=invalid, priority=[1]
        ).model_dump_json()
        assert asyncio.run(consolidate(api, notes, Usage())) == (
            notes,
            [0, 1, 2],
            False,
        )
    api.openai.side_effect = ProviderError()
    assert asyncio.run(consolidate(api, notes, Usage())) == (notes, [0, 1, 2], False)
