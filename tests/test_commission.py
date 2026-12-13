"""Exercise the editorial pipeline with synthetic frames and provider responses."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from ai_episode_reviewer import commission as panel
from ai_episode_reviewer.baseline import Frame
from ai_episode_reviewer.media.detail import Comparison, Strip, jpeg
from ai_episode_reviewer.narrative import analyze_episode, panel_enabled
from ai_episode_reviewer.providers import ProviderError
from ai_episode_reviewer.review_types import Episode, Proposals
from ai_episode_reviewer.schemas import Issue
from ai_episode_reviewer.usage import LUNA, TERRA, Usage


def episode(n=6):
    image = jpeg(np.ones((40, 30, 3), dtype=np.uint8))
    return Episode(
        n,
        [Frame(i + 0.5, image, f"shot {i}-{i + 1}s") for i in range(n)],
        [],
        [],
        list(range(n)),
    )


def proposal(t, description, category="story"):
    return Issue(
        timestamp=t, description=description, category=category, severity="minor"
    )


def edit(i, note="Trim this shot.", category="story", support=()):
    return panel.Edit(
        shot=i,
        support=list(support),
        category=category,
        note=note,
        priority=True,
        critical=False,
    )


def draft():
    return Proposals([], [], [], "summary")


def test_boundary_assignment_overlap_and_external_comparison():
    video = episode(65)
    notes = draft()
    notes.items = [
        ("Replay", proposal(41.98, "Earlier cut")),
        ("Compare", proposal(42.5, "Comparison")),
        ("Replay", proposal(44.0, "New cut")),
        ("Listening", proposal(42.1, "Audio only", "audio")),
    ]
    url = video.frames[0].url
    video.detail.comparisons = [Comparison(0.5, 42.5, "facial detail", url)]
    video.detail.inserts[42.5] = url
    sections = panel.windows(video, notes, video.frames)
    assert [i for w in sections for i in range(w.start, w.stop)] == list(range(65))
    assert 44 in sections[1].visible and 0 in sections[1].visible
    parts = sections[1].parts
    assert [p.get("detail") for p in parts].count("high") == 2
    assert "Earlier cut" in parts[-1]["text"] and "Audio only" not in str(parts)
    assert (
        "New cut" not in parts[-1]["text"]
        and "New cut" in sections[2].parts[-1]["text"]
    )


def test_only_visible_evidence_and_valid_owners_survive():
    window = panel.Window(2, 5, {1, 2, 3, 4, 5}, [])
    good = edit(3, category="continuity", support=[1])
    assert panel.grounded(
        [
            good,
            edit(1),
            edit(5),
            edit(3, category="audio"),
            edit(2, category="character_consistency", support=[4]),
            edit(3, category="continuity", support=[0]),
            edit(3, support=[-1]),
            edit(3, note=" "),
        ],
        window,
    ) == [good]


def test_pipeline_keeps_early_hypotheses_and_only_publishes_reviewed_edits():
    video = episode()
    video.frames.insert(2, Frame(2.0, video.frames[0].url, "cut boundary"))
    video.detail.strips[0.5] = Strip((0, 0.5), video.frames[0].url, "")
    seen = []

    async def respond(model, parts, usage, *, schema, **kwargs):
        name = schema["title"]
        seen.append(name)
        if name == "Memory":
            return '{"premise":"Test","characters":[],"beats":[],"unresolved_questions":[]}'
        if name == "Findings":
            return '{"issues":[{"frame_id":0,"description":"Unverified claim","category":"story","critical":false}]}'
        if name == "Edits":
            return '{"issues":[]}'
        if name == "Selection":
            assert "Unverified claim" in parts[-1]["text"]
            return panel.Selection(edits=[edit(4), edit(100)]).model_dump_json()
        if name == "Verdict":
            # The cheaper playback pass cannot discard a priority finding by itself.
            assert "Trim this shot." in str(parts) and "Hold this shot." in str(parts)
            return panel.Verdict(keep=[1], edits=[]).model_dump_json()
        assert name == "CrossCheck"
        if seen.count(name) == 1:
            return panel.CrossCheck(
                drop=[], edits=[edit(2, "Hold this shot.")]
            ).model_dump_json()
        return panel.CrossCheck(drop=[0], edits=[]).model_dump_json()

    api = SimpleNamespace(
        openai=respond, settings=SimpleNamespace(transcription_enabled=False)
    )
    review = asyncio.run(analyze_episode(api, video, Usage()))
    assert [i.description for i in review.issues] == ["Hold this shot."]
    assert review.priority_indices == [0] and review.evidence_seconds == [[2.5]]
    assert review.warnings == ["Visual review only. No transcript available."]
    assert seen.count("CrossCheck") == 2


def test_assembly_maps_audio_and_deduplicates_in_time_order():
    video = episode()
    notes = draft()
    audio = proposal(1.8, "Lift the line.", "audio")
    notes.items = [("Story", proposal(1, "Ignore.", "audio")), ("Listening", audio)]
    change = edit(3, category="continuity", support=[0, 1, 1])
    review = panel.assemble(video, notes, video.frames, [change, change])
    assert review.issues[0] == audio and len(review.issues) == 2
    assert review.evidence_seconds == [[], [0.5, 1.5, 3.5]]
    assert review.priority_indices == [1]


def test_preserves_previous_notes_on_cross_window_drop_or_error():
    video = episode(25)
    notes = draft()
    original = [edit(1), edit(22, "Add a pause.")]
    api = SimpleNamespace(
        openai=AsyncMock(
            side_effect=[json.dumps({"drop": [1], "edits": []}), ProviderError()]
        )
    )
    result = asyncio.run(panel.playback(api, notes, video.frames, original, Usage()))
    assert result == original and notes.warnings
    api.openai.side_effect = [json.dumps({"drop": [99], "edits": []})]
    assert (
        asyncio.run(panel.reconcile(api, video.frames, notes, original, Usage()))
        == original
    )


def test_verification_routes_to_cheaper_model_and_fails_closed():
    video = episode()
    usage = Usage()
    usage.tokens(TERRA, 178000, 0)
    api = SimpleNamespace(openai=AsyncMock(side_effect=ProviderError()))
    with pytest.raises(ProviderError, match="verification unavailable"):
        asyncio.run(panel.commission(api, video, draft(), usage))
    assert api.openai.await_args.args[0] == LUNA
    usage.tokens(TERRA, 2000, 0)
    with pytest.raises(ProviderError, match="budget"):
        asyncio.run(panel.commission(api, video, draft(), usage))
    api.openai.assert_awaited_once()


def test_panel_bounds_count_only_shots():
    assert not panel_enabled(episode(4))
    assert panel_enabled(episode(5))
    assert panel_enabled(episode(120))
    assert not panel_enabled(episode(121))
    video = episode()
    video.duration = 181
    assert not panel_enabled(video)


def test_optional_check_invalid_note_ids_and_budget_protect_original():
    video = episode()
    notes = draft()
    original = [edit(1), edit(2, "Stay on the reaction.")]
    api = SimpleNamespace(openai=AsyncMock(return_value='{"keep":[99],"edits":[]}'))
    assert (
        asyncio.run(panel.proofread(api, video, notes, video.frames, original, Usage()))
        == original
    )
    assert notes.warnings
    usage = Usage()
    usage.tokens(TERRA, 169000, 0)
    assert (
        asyncio.run(panel.proofread(api, video, notes, video.frames, original, usage))
        == original
    )
    api.openai.assert_awaited_once()


def test_playback_prevents_repeating_the_same_shot_and_category():
    video = episode()
    notes = draft()
    original = [edit(2)]
    extra = [edit(2, "Tighten the same shot."), edit(2, "Fix text.", "visual_defects")]
    api = SimpleNamespace(
        openai=AsyncMock(
            return_value=panel.CrossCheck(drop=[0], edits=extra).model_dump_json()
        )
    )
    checked = asyncio.run(panel.playback(api, notes, video.frames, original, Usage()))
    assert checked == original + [extra[1]]


def test_timing_rejects_false_duration_and_requires_independent_changes():
    from ai_episode_reviewer.pacing import Timing

    video = episode()
    video.timing = [Timing(i, i + 1, 0.005, 0.2) for i in range(6)]
    notes = draft()
    notes.items = [("Replay", proposal(1.5, "A detail changed.", "continuity"))]
    valid = edit(1, "Match the color.", "continuity", [0])
    wrong = edit(2, "Match the light.", "continuity", [1])
    false = edit(3, "The four-second hold is excessive.")
    proposal_only = edit(4, "Extend the reaction by two seconds.")
    assert panel.supported_edits(
        video, notes, video.frames, [valid, wrong, false, proposal_only]
    ) == [valid, proposal_only]


def test_low_motion_holds_need_real_dialogue_on_both_sides():
    from ai_episode_reviewer.pacing import Timing, slow_holds
    from ai_episode_reviewer.schemas import Transcript

    lines = [
        Transcript(start=0, end=1, text="First"),
        Transcript(start=23, end=24, text="Last"),
    ]
    timing = [
        Timing(1, 5, 0, 0),
        Timing(5, 9, 0.02, 0.3),
        Timing(9, 12, 0.001, 0.2),
        Timing(12, 16, 0.005, 0.1),
        Timing(22, 26, 0.003, 0.2),
    ]
    assert slow_holds(timing, []) == []
    assert slow_holds(timing, lines) == [3]
    video = episode(5)
    video.duration = 26
    video.timing = timing
    notes = draft()
    notes.lines = lines
    report = panel.assemble(video, notes, video.frames, [])
    assert len(report.issues) == 1 and not report.priority_indices
    assert report.evidence_seconds == [[2.5, 3.5, 4.5]]
    notes.transcription_complete = False
    assert panel.assemble(video, notes, video.frames, []).issues == []


def test_reconciliation_cannot_replace_good_evidence_with_an_invalid_shot():
    video = episode()
    notes = draft()
    existing = [edit(2)]
    api = SimpleNamespace(
        openai=AsyncMock(
            return_value=panel.CrossCheck(drop=[0], edits=[edit(100)]).model_dump_json()
        )
    )
    assert (
        asyncio.run(panel.reconcile(api, video.frames, notes, existing, Usage()))
        == existing
    )
    assert notes.warnings
