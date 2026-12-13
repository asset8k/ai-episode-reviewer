"""Commission editor-ready notes from independent proposals and the underlying footage."""

import asyncio
import json
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from math import ceil

from pydantic import StrictBool, StrictInt, ValidationError

from .baseline import Frame
from .direction import boards
from .editorial import JUDGE, PLAYBACK, RECONCILE, REFEREE
from .pacing import credible_duration, slow_holds
from .providers import ProviderError, Providers
from .review_types import Episode, NarrativeReview, Proposals, distinct_priorities
from .schemas import Category, Issue, Schema
from .usage import LUNA, RATES, TARGET_USD, TERRA, Usage


class Edit(Schema):
    shot: StrictInt
    support: list[StrictInt]
    category: Category
    note: str
    priority: StrictBool
    critical: StrictBool


class Selection(Schema):
    edits: list[Edit]


class CrossCheck(Selection):
    drop: list[StrictInt]


@dataclass(frozen=True)
class Window:
    start: int
    stop: int
    visible: set[int]
    parts: list[dict]


def text_part(s: str) -> dict:
    return {"type": "input_text", "text": s}


def photo(url: str, detail: str = "low") -> dict:
    return {"type": "input_image", "image_url": url, "detail": detail}


def shot_index(episode: Episode, ids: dict[float, int], n: Issue) -> int:
    """Use exact midpoints first. Boundary samples belong to the shot starting there."""
    if n.timestamp in ids:
        return ids[n.timestamp]
    return bisect_right(episode.cuts, n.timestamp) - 1


def hypotheses(
    episode: Episode, draft: Proposals, shots: list[Frame]
) -> dict[int, list[list[str]]]:
    ids = {f.timestamp: i for i, f in enumerate(shots)}
    hints: dict[int, list[list[str]]] = {}
    for reader, n in draft.items:
        if n.category == "audio":
            continue
        i = shot_index(episode, ids, n)
        if 0 <= i < len(shots):
            hints.setdefault(i, []).append([reader, n.description])
    return hints


def windows(episode: Episode, draft: Proposals, shots: list[Frame]) -> list[Window]:
    """Overlap context but give each shot a single owner. Assign boundaries by time."""
    ids = {f.timestamp: i for i, f in enumerate(shots)}
    hints = hypotheses(episode, draft, shots)
    # Balance adjacent sequences to avoid a one-shot final round.
    width = ceil(len(shots) / ceil(len(shots) / 32))
    result = []
    for start in range(0, len(shots), width):
        stop = min(start + width, len(shots))
        visible = set(range(max(0, start - 3), min(len(shots), stop + 3)))
        pairs = [
            p
            for p in episode.detail.comparisons
            if start <= ids.get(p.after, -1) < stop and p.before in ids
        ]
        pairs.sort(
            key=lambda p: (
                not any(x[0] == "Compare" for x in hints.get(ids[p.after], []))
            )
        )
        pairs = pairs[:6]
        visible.update(ids[p.before] for p in pairs)
        low = shots[max(0, start - 3)].timestamp - 3
        high = shots[min(len(shots) - 1, stop + 2)].timestamp + 3
        data = {
            "episode_seconds": round(episode.duration, 2),
            "summary_may_be_inaccurate": draft.memory,
            "lines_approximate_no_speaker_labels": [
                [round(l.start, 2), round(l.end, 2), l.text]
                for l in draft.lines
                if l.end > low and l.start < high
            ],
        }
        parts = [
            text_part(
                JUDGE
                + f"\nOnly publish findings anchored on shot IDs {start} through {stop - 1}. Other shots are context.\n"
                + json.dumps(data, ensure_ascii=False)
            )
        ]
        parts.extend(boards(shots, [], ids=sorted(visible), columns=2))
        for t, url in episode.detail.inserts.items():
            if start <= ids.get(t, -1) < stop:
                parts.extend(
                    [text_part(f"Larger view of shot {ids[t]}"), photo(url, "high")]
                )
        for p in pairs:
            parts.extend(
                [
                    text_part(
                        f"Possible comparison, left shot {ids[p.before]}, right {ids[p.after]} · {p.kind}. Verify same subject."
                    ),
                    photo(p.url, "high"),
                ]
            )
        # Supply chronological motion evidence at the most contested cuts.
        ranked = sorted(range(start, stop), key=lambda i: -len(hints.get(i, [])))
        shown = 0
        for i in ranked:
            strip = episode.detail.strips.get(shots[i].timestamp)
            if strip and len(hints.get(i, [])) >= 2:
                parts.extend(
                    [
                        text_part(
                            f"Within shot {i}, {len(strip.times)} samples left to right then top to bottom. Ignore empty padding."
                        ),
                        photo(strip.url),
                    ]
                )
                shown += 1
                if shown == 4:
                    break
        parts.append(
            text_part(
                "Unverified hypotheses by shot and reader. Challenge each against the supplied evidence.\n"
                + json.dumps(
                    {i: hints[i][:8] for i in range(start, stop) if i in hints},
                    ensure_ascii=False,
                )
            )
        )
        result.append(Window(start, stop, visible, parts))
    return result


def grounded(edits: list[Edit], window: Window) -> list[Edit]:
    """Require a real owner, no fabricated support, and a before view for changes."""
    accepted = []
    for edit in edits:
        if not window.start <= edit.shot < window.stop or edit.category == "audio":
            continue
        if not 0 < len(edit.note) <= 500 or not set(edit.support) <= window.visible:
            continue
        if edit.category in {"character_consistency", "continuity"} and not any(
            i < edit.shot for i in edit.support
        ):
            continue
        accepted.append(edit)
    return accepted


def estimate(parts: list[dict], model: str, output: int) -> Decimal:
    # Reserve for the schema, full allowed output, images and untrusted text.
    inputs = 450 + sum(
        len(p["text"].encode()) // 3 + 6
        if p["type"] == "input_text"
        else (560 if p["detail"] == "high" else 280)
        for p in parts
    )
    a, b = RATES[model]
    return (inputs * a + output * b) / 1_000_000


async def resolve(
    api: Providers,
    model: str,
    parts: list[dict],
    usage: Usage,
    response: type[Selection],
    limit: int,
):
    try:
        raw = await api.openai(
            model, parts, usage, schema=response.model_json_schema(), max_tokens=limit
        )
        return response.model_validate_json(raw)
    except (ProviderError, ValidationError, KeyError):
        return None


async def reconcile(
    api: Providers,
    shots: list[Frame],
    draft: Proposals,
    edits: list[Edit],
    usage: Usage,
) -> list[Edit]:
    # A fresh, inexpensive whole-cut pass sees across the window seams. Preserve
    # the checked set on bad identifiers, truncation, outage or budget exhaustion.
    remaining = TARGET_USD - usage.estimated_usd
    if remaining < Decimal("0.002"):
        return edits
    parts = [text_part(RECONCILE)]
    parts.extend(await asyncio.to_thread(boards, shots, draft.lines))
    rows = [[i, e.shot, e.note] for i, e in enumerate(edits)]
    parts.append(
        text_part(
            "Local edits [note ID, shot ID, text]: "
            + json.dumps(rows, ensure_ascii=False)
        )
    )
    limit = 1024
    model = TERRA if estimate(parts, TERRA, limit) <= remaining else LUNA
    if estimate(parts, model, limit) > remaining:
        return edits
    result = await resolve(api, model, parts, usage, CrossCheck, limit)
    if not result or not set(result.drop) <= set(range(len(edits))):
        draft.warnings.append("Whole-cut check unavailable. Kept the sequence reviews.")
        return edits
    whole = Window(0, len(shots), set(range(len(shots))), parts)
    extra = grounded(result.edits[:6], whole)
    if result.edits and not extra:
        draft.warnings.append("Invalid whole-cut evidence. Kept the sequence reviews.")
        return edits
    return [e for i, e in enumerate(edits) if i not in result.drop] + extra


def playback_windows(
    draft: Proposals,
    shots: list[Frame],
    edits: list[Edit],
    *,
    width_limit: int = 24,
    prompt: str = PLAYBACK,
) -> list[Window]:
    """Independent coverage check. Omit the rejected proposals to avoid anchoring."""
    result = []
    width = ceil(len(shots) / ceil(len(shots) / width_limit))
    for start in range(0, len(shots), width):
        stop = min(start + width, len(shots))
        visible = range(max(0, start - 2), min(len(shots), stop + 2))
        low, high = (
            shots[visible.start].timestamp - 2,
            shots[visible.stop - 1].timestamp + 2,
        )
        lines = [l for l in draft.lines if l.end > low and l.start < high]
        parts = [
            text_part(
                prompt
                + f"\nOnly edit shots {start} through {stop - 1}. Neighboring shots are context. "
            )
        ]
        parts.extend(boards(shots, lines, ids=list(visible), columns=2))
        rows = [
            [i, e.shot, e.note] for i, e in enumerate(edits) if start <= e.shot < stop
        ]
        parts.append(
            text_part(
                "Existing [note ID, shot ID, text]: "
                + json.dumps(rows, ensure_ascii=False)
            )
        )
        result.append(Window(start, stop, set(visible), parts))
    return result


async def playback(
    api: Providers,
    draft: Proposals,
    shots: list[Frame],
    edits: list[Edit],
    usage: Usage,
) -> list[Edit]:
    """Revisit coverage without letting one sequence discard a neighbor's edits."""
    sections = await asyncio.to_thread(playback_windows, draft, shots, edits)
    limit = 1480
    remaining = TARGET_USD - usage.estimated_usd

    def reserve(model):
        return sum(estimate(w.parts, model, limit) for w in sections)

    model = TERRA if reserve(TERRA) <= remaining else LUNA
    if reserve(model) > remaining:
        return edits
    results = await asyncio.gather(
        *(resolve(api, model, w.parts, usage, CrossCheck, limit) for w in sections)
    )
    drops = set()
    extra = []
    failed = False
    for w, report in zip(sections, results, strict=True):
        owned = {i for i, e in enumerate(edits) if w.start <= e.shot < w.stop}
        if report is None or not set(report.drop) <= owned:
            failed = True
            continue
        additions = grounded(report.edits[:10], w)
        if report.edits and not additions:
            failed = True
            continue
        drops.update(report.drop)
        extra.extend(additions)
    if failed:
        draft.warnings.append(
            "Some playback checks were unavailable. Kept the previous edits for those shots."
        )
    # A shorter context can lose the evidence behind a priority note.
    # Keep it and avoid publishing another fix for the same shot and category.
    kept = [
        e for i, e in enumerate(edits) if i not in drops or e.priority or e.critical
    ]
    occupied = {(e.shot, e.category) for e in kept}
    for e in extra:
        key = (e.shot, e.category)
        if key in occupied:
            continue
        if model == LUNA and not e.priority and not e.critical:
            continue
        occupied.add(key)
        kept.append(e)
    return kept


class Verdict(Selection):
    keep: list[StrictInt]


def proof_windows(
    episode: Episode, draft: Proposals, shots: list[Frame], edits: list[Edit]
) -> list[Window]:
    sections = playback_windows(draft, shots, edits, width_limit=16, prompt=REFEREE)
    for w in sections:
        # Include motion samples for disputed timing and performance claims.
        candidates = sorted({e.shot for e in edits if w.start <= e.shot < w.stop})
        strips = [
            (i, episode.detail.strips.get(shots[i].timestamp)) for i in candidates
        ]
        samples = [(i, s) for i, s in strips if s]
        samples.sort(key=lambda pair: -len(pair[1].times))
        for i, s in samples[:4]:
            w.parts.extend(
                [
                    text_part(
                        f"More samples WITHIN shot {i}, across then down. Ignore empty padding."
                    ),
                    photo(s.url),
                ]
            )
    return sections


async def proofread(
    api: Providers,
    episode: Episode,
    draft: Proposals,
    shots: list[Frame],
    edits: list[Edit],
    usage: Usage,
) -> list[Edit]:
    # Keep a buffer for variable request costs. Skip optional work as a unit.
    remaining = TARGET_USD - usage.estimated_usd - Decimal("0.012")
    if remaining <= 0 or not edits:
        return edits
    sections = await asyncio.to_thread(proof_windows, episode, draft, shots, edits)
    limit = 1408

    # The smaller model confused neighboring panels with split screens
    # in development. This last check is optional and uses Terra only.
    if sum(estimate(w.parts, TERRA, limit) for w in sections) > remaining:
        return edits
    gate = asyncio.Semaphore(4)

    async def check(w):
        async with gate:
            return await resolve(api, TERRA, w.parts, usage, Verdict, limit)

    results = await asyncio.gather(*(check(w) for w in sections))
    kept = []
    failed = False
    rhythm = {n.timestamp for reader, n in draft.items if reader == "Rhythm"}
    for w, report in zip(sections, results, strict=True):
        owned = {i for i, e in enumerate(edits) if w.start <= e.shot < w.stop}
        if report is None or not set(report.keep) <= owned:
            failed = True
            kept.extend(edits[i] for i in sorted(owned))
            continue
        extra = grounded(report.edits[:7], w)
        if report.edits and not extra:
            failed = True
            kept.extend(edits[i] for i in sorted(owned))
            continue
        # A later still cannot disprove a fleeting cut or obscured insert
        # identified independently in the rhythm pass. Require a short shot.
        replacements = {(e.shot, e.category) for e in extra}
        for i in sorted(owned):
            e = edits[i]
            short = (
                len(episode.timing) == len(shots)
                and episode.timing[e.shot].seconds <= 1.5
            )
            timed = short and (
                e.priority
                or shots[e.shot].timestamp in rhythm
                or episode.timing[e.shot].seconds < 0.75
            )
            if (i in report.keep or timed) and (e.shot, e.category) not in replacements:
                kept.append(e)
        kept.extend(extra)
    if failed:
        draft.warnings.append(
            "Some final checks failed. Kept the earlier edits for those shots."
        )
    return kept


def supported_edits(
    episode: Episode, draft: Proposals, shots: list[Frame], edits: list[Edit]
) -> list[Edit]:
    """Screen isolated claims against independent shot nominations and measured time.

    Agreement on the shot is a weak signal. A proposed physical change also
    needs an independent continuity nomination. A fleeting shot can support
    a timing suggestion even when the earlier readers skipped it.
    """
    if len(episode.timing) != len(shots):
        return edits
    ids = {f.timestamp: i for i, f in enumerate(shots)}
    physical = {"continuity", "character_consistency"}
    visual = [
        (shot_index(episode, ids, n), n.category)
        for _, n in draft.items
        if n.category != "audio"
    ]
    seen = {i for i, _ in visual}
    changes = {i for i, category in visual if category in physical}
    accepted = []
    for e in edits:
        timing = episode.timing[e.shot]
        if not credible_duration(e.note, timing):
            continue
        if e.category in physical and e.shot not in changes:
            continue
        if seen and e.shot not in seen and not e.critical and timing.seconds > 1.5:
            continue
        accepted.append(e)
    return accepted


def assemble(
    episode: Episode, draft: Proposals, shots: list[Frame], edits: list[Edit]
) -> NarrativeReview:
    if len(episode.timing) == len(shots):
        edits = supported_edits(episode, draft, shots, edits)
        occupied = {e.shot for e in edits}
        if draft.transcription_complete:
            for i in slow_holds(episode.timing, draft.lines):
                if i in occupied:
                    continue
                seconds = episode.timing[i].seconds
                edits.append(
                    Edit(
                        shot=i,
                        support=[j for j in (i - 1, i + 1) if 0 <= j < len(shots)],
                        category="story",
                        priority=False,
                        critical=False,
                        note=f"This {seconds:.1f}-second shot has little movement between lines. Try trimming the hold to bring the next beat forward.",
                    )
                )
    issues = []
    evidence = []
    priority = []
    unique = set()
    for e in edits:
        key = e.note.casefold()
        if key in unique:
            continue
        unique.add(key)
        if e.priority or e.critical:
            priority.append(len(issues))
        issues.append(
            Issue(
                timestamp=shots[e.shot].timestamp,
                category=e.category,
                severity="critical" if e.critical else "minor",
                description=e.note,
            )
        )
        evidence.append([shots[i].timestamp for i in sorted({e.shot, *e.support})])
    # Only the specialist that heard the original excerpts can issue audio edits.
    for source, n in draft.items:
        if (
            source == "Listening"
            and n.category == "audio"
            and n.description.casefold() not in unique
        ):
            unique.add(n.description.casefold())
            issues.append(n)
            evidence.append([])
    review = NarrativeReview(
        duration_seconds=episode.duration,
        issues=issues,
        priority_indices=priority,
        disputed_indices=[],
        evidence_seconds=evidence,
        transcript_segments=len(draft.lines),
        warnings=draft.warnings,
    ).chronological()
    review.priority_indices = distinct_priorities(review)
    return review


async def commission(
    api: Providers, episode: Episode, draft: Proposals, usage: Usage
) -> NarrativeReview:
    shots = [f for f in episode.frames if f.context != "cut boundary"]
    sections = await asyncio.to_thread(windows, episode, draft, shots)
    # Reserve all lower-cost windows first, then upgrade the busiest ones.
    limit = 1344
    costs = [estimate(w.parts, LUNA, limit) for w in sections]
    slack = TARGET_USD - usage.estimated_usd - sum(costs)
    if slack < 0:
        raise ProviderError("Insufficient budget to verify visual findings")
    models = [LUNA] * len(sections)
    for i in sorted(range(len(sections)), key=lambda j: -costs[j]):
        upgrade = estimate(sections[i].parts, TERRA, limit) - costs[i]
        if upgrade <= slack - Decimal("0.003"):
            models[i] = TERRA
            slack -= upgrade
    reports = await asyncio.gather(
        *(
            resolve(api, m, w.parts, usage, Selection, limit)
            for m, w in zip(models, sections, strict=True)
        )
    )
    edits = []
    failures = 0
    for w, report in zip(sections, reports, strict=True):
        valid = grounded(report.edits[:12], w) if report else []
        if report is None or (report.edits and not valid):
            failures += 1
        edits.extend(valid)
    if failures == len(sections):
        raise ProviderError("Visual verification unavailable")
    if failures:
        draft.warnings.append(
            f"Visual verification incomplete for {failures} of {len(sections)} sequences."
        )
    edits = await reconcile(api, shots, draft, edits, usage)
    edits = await playback(api, draft, shots, edits, usage)
    edits = await proofread(api, episode, draft, shots, edits, usage)
    return assemble(episode, draft, shots, edits)
