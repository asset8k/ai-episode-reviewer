"""Commission editor-ready notes from independent proposals and the underlying footage."""

import asyncio
import json
import re
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from math import ceil

from pydantic import PrivateAttr, StrictBool, StrictInt, ValidationError

from .baseline import Frame
from .direction import boards
from .editorial import JUDGE, PLAYBACK, RECONCILE, REFEREE
from .pacing import credible_duration, slow_holds
from .providers import ProviderError, Providers
from .review_types import Episode, NarrativeReview, Proposals, distinct_priorities
from .schemas import Category, Issue, Schema
from .usage import LUNA, TERRA, Usage, estimate_request


class Edit(Schema):
    shot: StrictInt
    support: list[StrictInt]
    category: Category
    note: str
    priority: StrictBool
    critical: StrictBool
    # Providers cannot set provenance through the response schema.
    _confirmed: bool = PrivateAttr(default=False)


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
                not any(x[0] == "Compare" for x in hints.get(ids[p.after], [])),
                not p.focus,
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
                        f"Possible comparison, left shot {ids[p.before]}, right {ids[p.after]} · {p.kind}. Search cue only: {p.focus}. Verify same subject."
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


def estimate(
    parts: list[dict], model: str, output: int, response: type[Schema]
) -> Decimal:
    return estimate_request(model, parts, output, schema=response.model_json_schema())


def fix_key(edit: Edit) -> tuple[int, str, tuple[str, ...]]:
    """Merge obvious rephrasings without suppressing other work on the same shot."""
    aliases = {"tighten": "trim", "shorten": "trim", "lengthen": "extend"}
    words = re.findall(r"[\w']+", edit.note.casefold())
    key = tuple(
        aliases.get(w, w) for w in words if w not in {"this", "the", "same", "a", "an"}
    )
    return edit.shot, edit.category, key


def distinct(edits: list[Edit]) -> list[Edit]:
    unique = {}
    for edit in edits:
        unique.setdefault(fix_key(edit), edit)
    return list(unique.values())


async def resolve[Result: Schema](
    api: Providers,
    model: str,
    parts: list[dict],
    usage: Usage,
    response: type[Result],
    limit: int,
) -> Result | None:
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
    *,
    challenged: set[int] | None = None,
) -> list[Edit]:
    """Append whole-cut leads. Only Terra can act on objections or additions."""
    remaining = usage.remaining_usd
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
    # Leave room for the review of every local ID as well as the six additions.
    # Long timelines can exhaust a short output cap before returning valid JSON.
    limit = 2048
    if estimate(parts, LUNA, limit, CrossCheck) > remaining:
        return edits
    result = await resolve(api, LUNA, parts, usage, CrossCheck, limit)
    if not result or not set(result.drop) <= set(range(len(edits))):
        draft.warnings.append("Whole-cut check unavailable. Kept the sequence reviews.")
        return edits
    whole = Window(0, len(shots), set(range(len(shots))), parts)
    extra = grounded(result.edits[:6], whole)
    if result.edits and not extra:
        draft.warnings.append("Invalid whole-cut evidence. Kept the sequence reviews.")
        return edits
    if challenged is not None:
        challenged.update(result.drop)
    return distinct(edits + extra)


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
    *,
    challenged: set[int] | None = None,
) -> list[Edit]:
    """Revisit coverage without letting one sequence discard a neighbor's edits."""
    sections = await asyncio.to_thread(playback_windows, draft, shots, edits)
    limit = 1480
    remaining = usage.remaining_usd

    if sum(estimate(w.parts, LUNA, limit, CrossCheck) for w in sections) > remaining:
        return edits
    results = await asyncio.gather(
        *(resolve(api, LUNA, w.parts, usage, CrossCheck, limit) for w in sections)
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
    if challenged is not None:
        challenged.update(drops)
    # Keep the entire initial prefix stable. Only a valid final decision may remove it.
    return distinct(edits + extra)


class Verdict(Selection):
    keep: list[StrictInt]


PROOF_WIDTH = 20
PROOF_LIMIT = 1408
MIN_PROOF_LIMIT = 800
# Planning allowance per final read, released before the actual requests.
PROOF_ALLOWANCE = Decimal("0.016")


def proof_windows(
    episode: Episode,
    draft: Proposals,
    shots: list[Frame],
    edits: list[Edit],
    *,
    challenged: set[int] | None = None,
    lead_count: int | None = None,
) -> list[Window]:
    sections = playback_windows(
        draft, shots, edits, width_limit=PROOF_WIDTH, prompt=REFEREE
    )
    hints = hypotheses(episode, draft, shots)
    ids = {f.timestamp: i for i, f in enumerate(shots)}
    for w in sections:
        owned = {i: e for i, e in enumerate(edits) if w.start <= e.shot < w.stop}
        targets = {e.shot for e in owned.values()}
        disputed = {e.shot for i, e in owned.items() if challenged and i in challenged}
        # The local editor may have relied on a much earlier view. Show it again
        # outside the timeline, rather than presenting it as the preceding shot.
        refs = {i for e in owned.values() for i in e.support} - w.visible
        if refs:
            w.parts.append(
                text_part(
                    "Separate reference shots only. Gaps in IDs are omitted footage."
                )
            )
            w.parts.extend(boards(shots, [], ids=sorted(refs)))
            w.visible.update(refs)

        pairs = [
            p
            for p in episode.detail.comparisons
            if w.start <= ids.get(p.after, -1) < w.stop and p.before in ids
        ]
        pairs.sort(
            key=lambda p: (
                not any(h[0] == "Compare" for h in hints.get(ids[p.after], [])),
                not p.focus,
                ids[p.after] not in targets,
            )
        )
        for p in pairs[:2]:
            a, b = ids[p.before], ids[p.after]
            w.visible.add(a)
            w.parts.extend(
                [
                    text_part(
                        f"Comparison only. Left #{a}, right #{b}. {p.kind}. Verify identity and action first. Search cue only: {p.focus}"
                    ),
                    photo(p.url, "high"),
                ]
            )
        inserts = [
            i
            for i in range(w.start, w.stop)
            if shots[i].timestamp in episode.detail.inserts
        ]
        inserts.sort(
            key=lambda i: ("possible title" not in shots[i].context, i not in targets)
        )
        for i in inserts[:2]:
            w.parts.extend(
                [
                    text_part(f"Enlargement of #{i}"),
                    photo(episode.detail.inserts[shots[i].timestamp], "high"),
                ]
            )

        # Include motion even for overlooked shots, especially those with
        # competing assessments of their timing and performance.
        samples = [
            (i, episode.detail.strips[shots[i].timestamp])
            for i in range(w.start, w.stop)
            if shots[i].timestamp in episode.detail.strips
        ]
        samples.sort(
            key=lambda pair: (
                pair[0] not in disputed,
                pair[0] not in targets,
                -len(hints.get(pair[0], [])),
                -len(pair[1].times),
            )
        )
        for i, strip in samples[:4]:
            times = ", ".join(f"{t:.2f}" for t in strip.times)
            w.parts.extend(
                [
                    text_part(
                        f"WITHIN #{i}, across then down at {times}s. Ignore padding."
                    ),
                    photo(strip.url),
                ]
            )

        # Retain the original diagnosis even if a rewrite reduced it to generic advice.
        alternatives = {}
        for i in range(w.start, w.stop):
            rows = sorted(
                hints.get(i, []),
                key=lambda row: row[0] not in {"Compare", "Rhythm", "Director"},
            )
            chosen = {}
            for reader, text in rows:
                chosen.setdefault(reader, text[:220])
            if chosen:
                alternatives[i] = list(chosen.items())[:3]
        w.parts.append(
            text_part(
                "Additional evidence to check. Objections and alternative readings are unverified. "
                "Only the numbered existing list accepts keep IDs.\n"
                + json.dumps(
                    {
                        "challenged_note_ids": sorted(
                            set(owned) & (challenged or set())
                        ),
                        "second_opinion_note_ids": [
                            i
                            for i in owned
                            if lead_count is not None and i >= lead_count
                        ],
                        "supporting_shots_by_note": {
                            i: e.support for i, e in owned.items() if e.support
                        },
                        "alternative_readings_by_shot": alternatives,
                    },
                    ensure_ascii=False,
                )
            )
        )
    return sections


def proof_limit(pending: list[Window], remaining: Decimal) -> int:
    """Share spare output capacity when a shorter answer can cover every shot."""
    full = sum(estimate(w.parts, TERRA, PROOF_LIMIT, Verdict) for w in pending)
    if full <= remaining:
        return PROOF_LIMIT
    minimum = sum(estimate(w.parts, TERRA, MIN_PROOF_LIMIT, Verdict) for w in pending)
    if minimum > remaining:
        # Even the shortest answers cannot all fit. Reassess after this batch.
        return PROOF_LIMIT
    return MIN_PROOF_LIMIT + int(
        (PROOF_LIMIT - MIN_PROOF_LIMIT) * (remaining - minimum) / (full - minimum)
    )


async def proofread(
    api: Providers,
    episode: Episode,
    draft: Proposals,
    shots: list[Frame],
    edits: list[Edit],
    usage: Usage,
    *,
    lead_count: int | None = None,
    challenged: set[int] | None = None,
) -> list[Edit]:
    """Reprice after each pair of requests, protecting only the initial verified prefix."""
    if lead_count is None:
        lead_count = len(edits)
    sections = await asyncio.to_thread(
        proof_windows,
        episode,
        draft,
        shots,
        edits,
        challenged=challenged,
        lead_count=lead_count,
    )
    # Alternate ends so tight budgets still cover the opening and the payoff.
    pending = []
    for i in range((len(sections) + 1) // 2):
        pending.append(sections[i])
        if i != len(sections) - 1 - i:
            pending.append(sections[-1 - i])
    reports = {}
    while pending:
        remaining = usage.remaining_usd
        shared_limit = proof_limit(pending, remaining)
        batch = []
        for w in pending:
            limit = shared_limit
            price = estimate(w.parts, TERRA, limit, Verdict)
            if price > remaining and not batch:
                limit = MIN_PROOF_LIMIT
                price = estimate(w.parts, TERRA, limit, Verdict)
            if price <= remaining:
                batch.append((w, limit))
                remaining -= price
            if len(batch) == 2:
                break
        if not batch:
            break
        results = await asyncio.gather(
            *(resolve(api, TERRA, w.parts, usage, Verdict, limit) for w, limit in batch)
        )
        for (w, _), result in zip(batch, results, strict=True):
            pending.remove(w)
            reports[w.start] = result

    kept = []
    failed = skipped = 0
    for w in sections:
        owned = {i: e for i, e in enumerate(edits) if w.start <= e.shot < w.stop}
        report = reports.get(w.start)
        extra = grounded(report.edits, w) if report else []
        if (
            report is None
            or not set(report.keep) <= owned.keys()
            or len(extra) != len(report.edits)
            or len(extra) > 7
        ):
            skipped += int(w.start not in reports)
            failed += int(w.start in reports)
            kept.extend(e for i, e in owned.items() if i < lead_count)
            continue
        # Explicitly rejected notes stay rejected, including short or priority ones.
        # A new acting fix must not erase a kept timing fix on the same shot.
        approved = list(extra)
        for i in sorted(set(report.keep)):
            item = owned[i]
            if i >= lead_count:
                # A second opinion must be reissued by the final editor to earn priority.
                item = item.model_copy(update={"priority": False, "critical": False})
            approved.append(item)
        for item in approved:
            checked = item.model_copy()
            checked._confirmed = True
            kept.append(checked)
    if failed:
        draft.warnings.append(
            "Some final checks failed. Kept the earlier edits for those shots."
        )
    if skipped:
        draft.warnings.append(
            f"Final verification skipped {skipped} of {len(sections)} sequences for budget. Kept earlier checks."
        )
    return distinct(kept)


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
        corroborated = e._confirmed and any(i != e.shot for i in e.support)
        if (
            seen
            and e.shot not in seen
            and not (corroborated or e.critical)
            and timing.seconds > 1.5
        ):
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
    costs = [estimate(w.parts, LUNA, limit, Selection) for w in sections]
    slack = usage.remaining_usd - sum(costs)
    if slack < 0:
        raise ProviderError("Insufficient budget to verify visual findings")
    # Protect Terra final reads and low-cost discovery before upgrading any
    # local lead. The provider still preflights each actual request separately.
    proof_pool = PROOF_ALLOWANCE * ceil(len(shots) / PROOF_WIDTH)
    slack -= proof_pool + Decimal("0.010")
    models = [LUNA] * len(sections)
    for i in sorted(range(len(sections)), key=lambda j: -costs[j]):
        upgrade = estimate(sections[i].parts, TERRA, limit, Selection) - costs[i]
        if upgrade <= slack:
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
    edits = distinct(edits)
    lead_count = len(edits)
    challenged: set[int] = set()
    # Do not spend the last affordable final read on more suggestions.
    with usage.reserve(min(usage.remaining_usd, proof_pool)):
        edits = await reconcile(api, shots, draft, edits, usage, challenged=challenged)
        edits = await playback(api, draft, shots, edits, usage, challenged=challenged)
    edits = await proofread(
        api,
        episode,
        draft,
        shots,
        edits,
        usage,
        lead_count=lead_count,
        challenged=challenged,
    )
    return assemble(episode, draft, shots, edits)
