import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from ai_episode_reviewer.baseline import Frame
from ai_episode_reviewer.providers import ProviderError, Providers
from ai_episode_reviewer.schemas import Issue
from ai_episode_reviewer.usage import Usage
from ai_episode_reviewer.verification import Decision, Decisions, context, verify


def sample(count):
    frames = [
        Frame(i, f"image-{i}", f"shot {i}-{i + 1}s, prior guess") for i in range(count)
    ]
    notes = [
        Issue(timestamp=i, category="story", description=f"Shot {i}", severity="minor")
        for i in range(count)
    ]
    return frames, notes


def vote(note, verdict, frames):
    return Decision(
        note_id=note, evidence=frames, observation="Two people appear.", verdict=verdict
    )


def answer(*votes):
    return Decisions(decisions=list(votes)).model_dump_json()


def test_decisions_remap_times_and_exclude_unchecked():
    frames, notes = sample(5)
    api = AsyncMock(spec=Providers)
    api.openai.return_value = answer(
        vote(1, "reject", [0]),
        vote(2, "priority", [2, 1, 1]),
        vote(3, "keep", [2]),
        vote(4, "priority", [2]),
        vote(5, "priority", [4, 100]),
    )
    result = asyncio.run(verify(api, frames, notes, Usage()))
    assert result.issues == notes[1:]
    assert result.priority_indices == [0]
    assert result.evidence_seconds == [[1, 2], [2], [], []]
    assert result.unchecked_indices == [2, 3]
    parts = api.openai.await_args.args[1]
    assert not any("prior guess" in p.get("text", "") for p in parts)
    assert [p["image_url"] for p in parts if p["type"] == "input_image"] == [
        f.url for f in frames
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "invalid",
        answer(vote(1, "priority", [0]), vote(1, "reject", [0])),
        answer(vote(3, "keep", [0])),
        answer(),
    ],
)
def test_incomplete_check_never_clears_the_list(bad):
    frames, notes = sample(2)
    api = AsyncMock(spec=Providers)
    api.openai.return_value = bad
    result = asyncio.run(verify(api, frames, notes, Usage()))
    assert result.issues == notes
    assert result.unchecked_indices == [0, 1] and not result.priority_indices


def test_budget_favors_shortlist_and_preserves_order():
    frames, notes = sample(9)
    api = AsyncMock(spec=Providers)
    api.openai.return_value = answer(vote(1, "priority", [8]))
    result = asyncio.run(
        verify(api, frames, notes, Usage(), prior_usd=Decimal("0.195"), shortlist=[8])
    )
    api.openai.assert_awaited_once()
    assert result.priority_indices == [8] and result.issues == notes
    assert result.skipped_for_budget == 8
    assert result.unchecked_indices == list(range(8))


def test_partial_outage_and_zero_cost_paths():
    frames, notes = sample(9)
    api = AsyncMock(spec=Providers)
    api.openai.side_effect = [ProviderError(), answer(vote(1, "keep", [8]))]
    usage = Usage()
    assert not asyncio.run(verify(api, frames, [], usage)).issues
    api.openai.assert_not_awaited()
    result = asyncio.run(verify(api, frames, notes, usage))
    assert result.issues == notes and result.unchecked_indices == list(range(8))
    assert result.skipped_for_budget == 0
    usage.tokens("gpt-6.1-terra", 200000, 0)
    assert asyncio.run(verify(api, frames, notes, usage)).skipped_for_budget == 9
    assert api.openai.await_count == 2


def test_image_limit_always_includes_anchors():
    frames = [Frame(i / 20, "frame") for i in range(180)]
    anchors = {0, 1, 14, 55, 75, 98, 120, 179}
    ids = context(frames, anchors)
    assert len(ids) == 32 and anchors.issubset(ids)
    assert ids == sorted(set(ids))


def test_disputed_important_finding_goes_only_to_all():
    frames, notes = sample(3)
    api = AsyncMock(spec=Providers)
    api.openai.return_value = answer(
        vote(1, "reject", [0]), vote(2, "reject", [1]), vote(3, "priority", [1, 2])
    )
    result = asyncio.run(verify(api, frames, notes, Usage(), shortlist=[1]))
    assert result.issues == notes[1:]
    assert result.disputed_indices == [0]
    assert result.evidence_seconds == [[], [1, 2]]
    assert result.priority_indices == [1] and not result.unchecked_indices


def test_verification_uses_only_nearby_transcript_and_requires_comparable_views():
    from ai_episode_reviewer.schemas import Transcript

    frames, notes = sample(3)
    notes[0].category = "continuity"
    notes[1].category = "character_consistency"
    api = AsyncMock(spec=Providers)
    api.openai.return_value = answer(
        vote(1, "priority", [0, 0]), vote(2, "priority", [0, 1]), vote(3, "keep", [2])
    )
    lines = [
        Transcript(start=0, end=2, text="Where is the bag?"),
        Transcript(start=40, end=44, text="unrelated"),
    ]
    result = asyncio.run(verify(api, frames, notes, Usage(), lines=lines))
    assert result.priority_indices == [1] and len(result.issues) == 3
    prompt = api.openai.await_args.args[1][0]["text"]
    assert "Where is the bag?" in prompt and "unrelated" not in prompt
