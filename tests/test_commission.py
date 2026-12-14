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
    assert review.priority_indices == [] and review.evidence_seconds == [[2.5]]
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
    usage.tokens(TERRA, 196000, 0)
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
    usage.tokens(TERRA, 195000, 0)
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


def test_second_opinions_do_not_publish_or_veto_on_final_outage():
    video, notes = episode(), draft()
    original = edit(1, "Trim the empty hallway.")
    original.priority = False
    candidate = edit(2, "Replace the wide shot.")
    candidate.critical = True
    stages = []

    async def respond(model, parts, usage, *, schema, **kwargs):
        stages.append((model, schema["title"]))
        if schema["title"] == "Selection":
            return panel.Selection(edits=[original]).model_dump_json()
        if schema["title"] == "CrossCheck":
            assert model == LUNA
            return panel.CrossCheck(drop=[0], edits=[candidate]).model_dump_json()
        assert model == TERRA and schema["title"] == "Verdict"
        assert '"challenged_note_ids": [0]' in parts[-1]["text"]
        assert '"second_opinion_note_ids": [1]' in parts[-1]["text"]
        raise ProviderError("No response")

    review = asyncio.run(
        panel.commission(SimpleNamespace(openai=respond), video, notes, Usage())
    )
    assert len(stages) == 4 and review.warnings
    assert [n.description for n in review.issues] == [original.note]
    assert not review.priority_indices


def test_empty_lead_can_recover_missing_beat_with_real_neighbors():
    from ai_episode_reviewer.pacing import Timing

    video, notes = episode(), draft()
    video.timing = [Timing(i * 2, i * 2 + 2, 0.02, 0.5) for i in range(6)]
    notes.items = [("Clarity", proposal(1.5, "An unrelated suggestion."))]
    new = edit(
        4,
        "Show who is holding the camera before switching to its feed.",
        support=[3, 5],
    )
    new.priority = False
    assert not panel.supported_edits(video, notes, video.frames, [new])
    api = SimpleNamespace(
        openai=AsyncMock(
            return_value=panel.Verdict(keep=[], edits=[new]).model_dump_json()
        )
    )
    result = asyncio.run(panel.proofread(api, video, notes, video.frames, [], Usage()))
    review = panel.assemble(video, notes, video.frames, result)
    assert [n.description for n in review.issues] == [new.note]
    assert review.evidence_seconds == [[3.5, 4.5, 5.5]]
    assert "_confirmed" not in str(panel.Verdict.model_json_schema())


def test_same_shot_keeps_independent_fixes_and_respects_a_real_rejection():
    from ai_episode_reviewer.pacing import Timing

    video, notes = episode(), draft()
    video.timing = [Timing(i, i + 1, 0.01, 0.5) for i in range(6)]
    notes.items = [("Rhythm", proposal(2.5, "A disputed rhythm note."))]
    original = [edit(2, "Hold the reveal."), edit(2, "Take out the reverse.")]
    new = edit(2, "Shift the reaction from amusement to panic.", support=[1])
    api = SimpleNamespace(
        openai=AsyncMock(
            return_value=panel.Verdict(keep=[0], edits=[new]).model_dump_json()
        )
    )
    result = asyncio.run(
        panel.proofread(api, video, notes, video.frames, original, Usage())
    )
    assert {n.note for n in result} == {new.note, original[0].note}


def test_final_review_gets_specific_cues_and_distant_reference_images():
    video, notes = episode(43), draft()
    url = video.frames[0].url
    video.detail.comparisons = [
        Comparison(2.5, 38.5, "facial detail", url, "check cheek texture")
    ]
    video.detail.inserts[38.5] = url
    video.detail.strips[38.5] = Strip((38.1, 38.8), url, "")
    notes.items = [
        ("Compare", proposal(38.5, "The collar is now missing.", "continuity")),
        ("Listening", proposal(38.5, "Vocal delivery only.", "audio")),
    ]
    notes.items.extend(("Story", proposal(38.5, f"other {i}")) for i in range(6))
    w = panel.proof_windows(video, notes, video.frames, [edit(38, support=[0])])[-1]
    assert 0 in w.visible and 2 in w.visible and 7 not in w.visible
    text = "\n".join(p.get("text", "") for p in w.parts)
    assert "The collar is now missing" in text and "Vocal delivery only" not in text
    assert "check cheek texture" in text and "38.10, 38.80" in text
    assert sum(p.get("detail") == "high" for p in w.parts) == 2


def test_budget_skips_only_unaffordable_sections_and_retains_local_checks():
    from ai_episode_reviewer.usage import Charge

    video, notes = episode(60), draft()
    leads = [edit(i, f"Lead at {i}.") for i in (1, 21, 41)]
    extras = [edit(i, f"Unverified at {i}.") for i in (2, 22, 42)]
    windows = panel.proof_windows(
        video, notes, video.frames, leads + extras, lead_count=3
    )
    cost = sum(
        panel.estimate(w.parts, TERRA, panel.PROOF_LIMIT, panel.Verdict)
        for w in (windows[0], windows[2])
    )
    usage = Usage()
    usage.charges.append(Charge("earlier", usage.remaining_usd - cost))
    starts = []

    async def respond(model, parts, usage, *, schema, max_tokens):
        starts.append(parts[0]["text"].split("Only edit shots ")[-1].split()[0])
        price = panel.estimate(parts, model, max_tokens, panel.Verdict)
        with usage.reserve(price):
            await asyncio.sleep(0)
            usage.charges.append(Charge(model, price))
        return panel.Verdict(keep=[], edits=[]).model_dump_json()

    result = asyncio.run(
        panel.proofread(
            SimpleNamespace(openai=respond),
            video,
            notes,
            video.frames,
            leads + extras,
            usage,
            lead_count=3,
        )
    )
    assert starts == ["0", "40"]
    assert result == [leads[1]] and "1 of 3" in notes.warnings[-1]
    assert not usage.pending and not usage.remaining_usd


def test_reprices_after_a_small_answer_and_checks_remaining_window():
    from ai_episode_reviewer.usage import Charge

    video, notes = episode(41), draft()
    sections = panel.proof_windows(video, notes, video.frames, [])
    price = max(
        panel.estimate(w.parts, TERRA, panel.PROOF_LIMIT, panel.Verdict)
        for w in sections
    )
    usage = Usage()
    usage.charges.append(Charge("earlier", usage.remaining_usd - price * 2))
    busy = peak = calls = 0

    async def respond(model, parts, usage, *, schema, max_tokens):
        nonlocal busy, peak, calls
        assert model == TERRA
        with usage.reserve(panel.estimate(parts, model, max_tokens, panel.Verdict)):
            busy += 1
            calls += 1
            peak = max(busy, peak)
            await asyncio.sleep(0)
            usage.charges.append(Charge(model, price / 3))
            busy -= 1
        return panel.Verdict(keep=[], edits=[]).model_dump_json()

    asyncio.run(
        panel.proofread(
            SimpleNamespace(openai=respond), video, notes, video.frames, [], usage
        )
    )
    assert calls == 3 and peak == 2 and not notes.warnings


def test_overview_midpoints_and_board_metadata():
    import base64

    import cv2

    from ai_episode_reviewer.direction import boards
    from ai_episode_reviewer.narrative import overview_frames

    video = episode(60)
    middle = video.frames
    video.frames = [
        f
        for i, shot in enumerate(middle)
        for f in (Frame(i, shot.url, "cut boundary"), shot)
    ]
    overview = overview_frames(video)
    assert len(overview) == len({i for i, f in overview}) == 30
    assert overview[0] == (1, middle[0]) and overview[-1] == (119, middle[-1])
    assert all(f.context != "cut boundary" for _, f in overview)
    middle[1] = Frame(
        1.5,
        middle[1].url,
        "shot 1.00-1.75s, face near side edge, possible title or caption",
    )
    parts = boards(middle, [], ids=[0, 1], columns=2)
    assert "#1" in parts[1]["text"] and "possible title" in parts[1]["text"]
    data = base64.b64decode(parts[2]["image_url"].split(",")[1])
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert max(image.shape) <= 512 and image[:23, :].max() > 180
    assert image[28:, 255:257].mean() > 35 and image[28:, 120:126].mean() < 10


def test_proof_limit_spreads_partial_output_allowance_across_all_windows():
    video, notes = episode(92), draft()
    sections = panel.proof_windows(video, notes, video.frames, [])
    assert len(sections) == 5
    allowance = sum(
        panel.estimate(w.parts, TERRA, 978, panel.Verdict) for w in sections
    )
    assert panel.proof_limit(sections, allowance) == 978
    assert panel.proof_limit(sections, Usage().remaining_usd) == panel.PROOF_LIMIT


def test_wrong_window_decision_only_restores_that_windows_lead():
    video, notes = episode(37), draft()
    leads = [edit(0, "Tighten the entrance."), edit(36, "Tighten the exit.")]
    additions = [edit(4, "Reframe this."), edit(29, "Another suggestion.")]
    api = SimpleNamespace(
        openai=AsyncMock(
            side_effect=[
                panel.Verdict(keep=[3], edits=[]).model_dump_json(),
                panel.Verdict(keep=[3], edits=[]).model_dump_json(),
            ]
        )
    )
    checked = asyncio.run(
        panel.proofread(
            api, video, notes, video.frames, leads + additions, Usage(), lead_count=2
        )
    )
    assert [n.note for n in checked] == [leads[0].note, additions[1].note]
    assert not checked[-1].priority and notes.warnings


def test_novel_physical_change_needs_independent_support_even_after_proof():
    from ai_episode_reviewer.pacing import Timing

    video, notes = episode(), draft()
    video.timing = [Timing(i, i + 1, 0.01, 0.5) for i in range(6)]
    change = edit(
        5, "Restore the jacket collar.", category="character_consistency", support=[0]
    )
    api = SimpleNamespace(
        openai=AsyncMock(
            return_value=panel.Verdict(keep=[], edits=[change]).model_dump_json()
        )
    )
    checked = asyncio.run(panel.proofread(api, video, notes, video.frames, [], Usage()))
    assert checked and not panel.assemble(video, notes, video.frames, checked).issues
    notes.items = [("Compare", proposal(5.5, "Collar changes.", "continuity"))]
    assert panel.assemble(video, notes, video.frames, checked).evidence_seconds == [
        [0.5, 5.5]
    ]
