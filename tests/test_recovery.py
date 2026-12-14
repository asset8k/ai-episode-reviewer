"""Independent discovery, native-frame evidence and budget fallback."""

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest

from ai_episode_reviewer import recovery as r
from ai_episode_reviewer.baseline import Frame
from ai_episode_reviewer.media.detail import Comparison, Strip, jpeg
from ai_episode_reviewer.media.video import Transients
from ai_episode_reviewer.pacing import Timing
from ai_episode_reviewer.providers import ProviderError
from ai_episode_reviewer.review_types import Episode, NarrativeReview, Proposals
from ai_episode_reviewer.schemas import Issue
from ai_episode_reviewer.usage import LUNA, TERRA, Usage


def fixture(n=8):
    url = jpeg(np.full((80, 50, 3), 72, np.uint8))
    shots = [
        Frame(i + 0.5, url, f"shot {i}-{i + 1}s, possible title or caption")
        for i in range(n)
    ]
    episode = Episode(
        n,
        shots,
        [],
        [],
        list(range(n)),
        timing=[Timing(i, i + 1, 0.02, 0.3) for i in range(n)],
    )
    draft = Proposals([], [], [], "hidden summary")
    existing = Issue(
        category="story",
        timestamp=3.5,
        severity="critical",
        description="Trim the chair insert.",
    )
    draft.items.append(("Rhythm", existing))
    base = NarrativeReview(
        duration_seconds=n,
        issues=[existing],
        priority_indices=[0],
        disputed_indices=[],
        evidence_seconds=[[3.5]],
        warnings=[],
        transcript_segments=0,
    )
    return episode, draft, base


def test_transient_uses_actual_frames_and_resets_at_cuts(tmp_path):
    tracker = Transients()
    for i in range(10):
        thumb = np.zeros((90, 60, 3), np.uint8)
        if i == 4:
            thumb[20:60, 15:40] = 255
        tracker.add(i / 30, cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY), thumb)
    burst = tracker.finish(tmp_path, 0, 90)
    assert burst.times == [i / 30 for i in range(2, 7)]
    images = np.hsplit(cv2.imread(str(burst.path)), 5)
    assert images[2].shape == (60, 90, 3)
    assert [im.mean() > 10 for im in images] == [False, False, True, False, False]
    assert Transients().finish(tmp_path, 1, 0) is None


@pytest.mark.parametrize("lighting", [True, False])
def test_transient_ignores_global_flash_and_persistent_change(tmp_path, lighting):
    tracker = Transients()
    for i in range(10):
        thumb = np.zeros((64, 64, 3), np.uint8)
        if lighting and i == 4:
            thumb[:] = 255
        if not lighting and i >= 4:
            thumb[10:44, 13:40] = 255
        tracker.add(i / 24, thumb[:, :, 0], thumb)
    assert tracker.finish(tmp_path, 2, 0) is None


def test_new_story_and_bursts_need_confirmation_and_keep_evidence_aligned():
    episode, draft, base = fixture()
    times = (1.11, 1.15, 1.19, 1.23, 1.27)
    episode.detail.bursts[1.5] = Strip(times, episode.frames[1].url, "")
    calls = []

    async def respond(model, parts, usage, *, schema, max_tokens):
        calls.append(schema["title"])
        if schema["title"] == "StoryScan":
            assert model == TERRA and "hidden summary" not in str(parts)
            assert "chair insert" not in str(parts) and "possible title" not in str(
                parts
            )
            return json.dumps(
                {
                    "issues": [
                        {
                            "shot": 6,
                            "context": 3,
                            "note": "The visitor remains calm despite the alarm. Show her retreat.",
                        }
                    ]
                }
            )
        if schema["title"] == "PictureScan":
            return json.dumps(
                {
                    "issues": [
                        {
                            "sample": 0,
                            "category": "visual_defects",
                            "note": "The handle briefly separates. Restore contact.",
                        }
                    ]
                }
            )
        if schema["title"] == "Confirmation":
            assert model == TERRA and "center at 1.190s" in str(parts)
            return '{"publish":[0,1],"repairs":[]}'
        assert schema["title"] == "MobileCheck"
        return '{"decisions":[]}'

    result = asyncio.run(
        r.recover(SimpleNamespace(openai=respond), episode, draft, base, Usage())
    )
    assert calls == ["StoryScan", "PictureScan", "Confirmation", "MobileCheck"]
    assert [n.timestamp for n in result.issues] == [1.19, 3.5, 6.5]
    assert result.evidence_seconds == [list(times), [3.5], [3.5, 6.5]]
    assert (
        result.priority_indices == [1]
        and len(base.issues) == 1
        and base.priority_indices == [0]
    )


def test_picture_evidence_pairs_and_transients_are_not_interchangeable():
    episode, _, base = fixture()
    shots = episode.frames
    episode.detail.comparisons = [
        Comparison(0.5, 4.5, "wardrobe", shots[1].url),
        Comparison(4.5, 1.5, "invalid", shots[0].url),
    ]
    episode.detail.bursts[1.5] = Strip((1.1, 1.2, 1.3, 1.4, 1.5), shots[1].url, "")
    samples = r.samples(episode, shots, base)
    scan = r.PictureScan(
        issues=[
            r.Defect(sample=i, category="continuity", note="Match the lapel.")
            for i in [-1, 0, 1, 4]
        ]
    )
    matches = r.picture_candidates(scan, samples)
    assert len(matches) == 1 and matches[0].sample.times == (0.5, 4.5)
    assert matches[0].support == (0,)


def test_invalid_ownership_duration_and_candidate_ids_cannot_publish():
    episode, _, _ = fixture()
    block = r.Sequence(1, 4, [], 1)
    repair = r.Repair(shot=2, context=1, note="Clarify who signaled.", category="story")
    cases = [
        repair.model_copy(update=change)
        for change in (
            {"context": 2},
            {"context": 7},
            {"shot": 4},
            {"note": "Trim the five-second pause."},
        )
    ]
    result = r.Confirmation(publish=[], repairs=cases)
    assert not r.accepted(result, block, {0, 1, 2, 3, 4}, episode.frames, episode)
    result = r.Confirmation(publish=[-1], repairs=[repair])
    assert not r.accepted(result, block, {0, 1, 2, 3, 4}, episode.frames, episode)


def test_ranking_does_not_duplicate_a_fix_or_hide_a_second_issue():
    episode, draft, base = fixture()
    hints = [
        r.Beat(shot=3, context=2, note="Shorten this chair insert."),
        r.Beat(shot=3, context=4, note="Show who moved the chair."),
        r.Beat(shot=6, context=3, note="Start the reveal on her face."),
        r.Beat(shot=7, context=7, note="No supporting evidence."),
    ]
    candidates = r.story_candidates(r.StoryScan(issues=hints), episode.frames)
    kept = r.ranked(episode, draft, episode.frames, base, candidates)
    assert [x.shot for x in kept] == [6, 3]
    assert len(r.merge(base, episode.frames, kept + kept).issues) == 3


def test_mobile_checks_only_selected_shots_with_a_real_neighbor():
    episode, draft, base = fixture()
    shots = episode.frames
    shots[0] = Frame(0.5, shots[0].url, "shot 0-1s, similar to preceding view")
    shots[1] = Frame(1.5, shots[0].url, "shot 1-2s")
    targets = r.mobile_targets(episode, shots, draft, base)
    assert 0 not in targets and targets[1] == "timing" and targets[2] == "graphics"
    result = r.MobileCheck(
        decisions=[
            r.MobileDecision(
                shot=i, context=j, note="Separate the title lines.", decision="layout"
            )
            for i, j in [(0, 1), (1, 2), (2, 3), (4, 7)]
        ]
    )
    assert [c.shot for c in r.mobile_edits(result, targets, shots, episode)] == [2]
    result.decisions.append(result.decisions[2])
    assert not r.mobile_edits(result, targets, shots, episode)


def test_short_budget_and_unknown_billing_do_not_dispatch():
    ep, draft, base = fixture()
    api = SimpleNamespace(openai=AsyncMock())
    for amount in (Decimal("0.191"), Decimal(0)):
        usage = Usage()
        usage.uncertain = Decimal("0.01") if not amount else Decimal(0)
        with usage.reserve(amount):
            assert asyncio.run(r.recover(api, ep, draft, base, usage)) is base
    api.openai.assert_not_awaited()


def test_unconfirmed_discovery_stops_all_followup_calls():
    ep, draft, base = fixture()
    ep.detail.comparisons = [Comparison(0.5, 4.5, "prop", ep.frames[0].url)]
    usage = Usage()

    async def interrupted(model, parts, ledger, *, schema, max_tokens):
        ledger.uncertain += Decimal("0.01")
        raise ProviderError("No confirmed usage")

    api = SimpleNamespace(openai=AsyncMock(side_effect=interrupted))
    assert asyncio.run(r.recover(api, ep, draft, base, usage)) is base
    api.openai.assert_awaited_once()
    assert api.openai.await_args.kwargs["schema"]["title"] == "StoryScan"


def test_luna_picture_discovery_cannot_publish_after_verifier_outage():
    ep, draft, base = fixture()
    ep.detail.comparisons = [Comparison(0.5, 4.5, "prop", ep.frames[0].url)]
    api = SimpleNamespace(
        openai=AsyncMock(
            side_effect=[
                '{"issues":[{"sample":0,"category":"continuity","note":"A prop changes."}]}',
                ProviderError(),
            ]
        )
    )
    usage = Usage()
    with usage.reserve(usage.remaining_usd - Decimal("0.011")):
        assert asyncio.run(r.recover(api, ep, draft, base, usage)) is base
    assert [call.args[0] for call in api.openai.await_args_list] == [LUNA, TERRA]


def test_playback_validates_combined_duration_and_neighbors():
    ep, draft, base = fixture()
    ep.timing[1:3] = [
        Timing(1, 1.4, 0.01, 0.5, faces=1),
        Timing(1.4, 1.6, 0.01, 0.5, faces=1),
    ]
    ep.frames[1:3] = [Frame(1.2, ep.frames[0].url), Frame(1.5, ep.frames[0].url)]
    api = SimpleNamespace(
        openai=AsyncMock(
            return_value=json.dumps(
                {
                    "issues": [
                        {
                            "shot": 1,
                            "context": 2,
                            "note": "Only 0.60 seconds across both views. Hold.",
                        },
                        {"shot": 2, "context": 1, "note": "Only 0.60 seconds. Hold."},
                        {"shot": 4, "context": 3, "note": "Unrequested."},
                        {"shot": 2, "context": 7, "note": "Too far."},
                    ]
                }
            )
        )
    )
    got = asyncio.run(r.playback_review(api, ep, ep.frames, draft, base, Usage()))
    assert [n.timestamp for n in got.issues] == [1.2, 3.5]
    assert got.priority_indices == [1]
    assert got.evidence_seconds[0] == [1.2, 1.5]
    assert api.openai.await_args.args[0] == TERRA


def test_local_pacing_uses_face_change_dialogue_and_measured_samples():
    from ai_episode_reviewer.schemas import Transcript

    ep, draft, base = fixture()
    ep.timing[1:3] = [
        Timing(1, 1.6, 0.01, 0.5, faces=1),
        Timing(1.6, 2.2, 0.01, 0.5, faces=2),
    ]
    ep.frames[1:3] = [Frame(1.3, ep.frames[0].url), Frame(1.9, ep.frames[0].url)]
    ep.detail.strips[1.3] = Strip((1.0, 1.3, 1.5), ep.frames[0].url, "")
    assert r.protect_short_edits(ep, ep.frames, draft, base) is base
    draft.lines = [Transcript(start=1.2, end=1.8, text="Wait!")]
    got = r.protect_short_edits(ep, ep.frames, draft, base)
    assert got.evidence_seconds[0] == [1, 1.3, 1.5, 1.9]
    assert r.protect_short_edits(ep, ep.frames, draft, got) is got
    ep.timing[2] = Timing(1.6, 2.2, 0.01, 0.5, faces=2, similar_to_previous=True)
    assert r.protect_short_edits(ep, ep.frames, draft, base) is base


def test_obstructed_insert_requires_motion_and_rhythm_read():
    ep, draft, base = fixture()
    note = Issue(
        timestamp=1.5,
        category="visual_defects",
        severity="critical",
        description="The label is obscured. Show it clearly.",
    )
    draft.items.append(("Rhythm", note))
    ep.detail.strips[1.5] = Strip((1, 1.5, 1.9), ep.frames[1].url, "")
    assert r.protect_short_edits(ep, ep.frames, draft, base) is base
    ep.timing[1] = Timing(1, 2, 0.05, 0.5, peak_speed=0.6)
    got = r.protect_short_edits(ep, ep.frames, draft, base)
    assert got.issues[0].severity == "minor" and got.priority_indices == [1]
    draft.items[-1] = ("Director", note)
    assert r.protect_short_edits(ep, ep.frames, draft, base) is base
