"""Screen nearby pairs offline. Human judgments take precedence over suggestions."""

import re
from collections import Counter
from typing import Annotated, Literal

import networkx as nx
from pydantic import Field, PositiveInt

from ai_episode_reviewer.schemas import Review, Schema

from .dataset import Cut

Decision = (
    Annotated[PositiveInt, Field(strict=True)] | Literal["valid_extra", "incorrect"]
)


class Run(Schema):
    video: str
    review: Review
    elapsed_seconds: float = Field(ge=0)
    cost_usd: float = Field(ge=0)
    # Zero-based indices into review.issues, in chronological order.
    priority_indices: list[int] | None = None
    evidence_seconds: list[list[float]] | None = None
    disputed_indices: list[int] | None = None
    # One decision per prediction in order. Reference IDs start at 1.
    decisions: list[Decision] | None = None

    def priority_only(self) -> "Run":
        """Apply the UI selection to issues, labels and frame references alike."""
        indices = self.priority_indices
        size = len(self.review.issues)
        if (
            indices is None
            or sorted(set(indices)) != indices
            or any(i < 0 or i >= size for i in indices)
        ):
            raise ValueError("Expected ordered priority indices within the review")

        def subset(items):
            if items is None:
                return None
            if len(items) != size:
                raise ValueError("Expected one entry per issue before filtering")
            return [items[i] for i in indices]

        return self.model_copy(
            update={
                "review": Review(
                    duration_seconds=self.review.duration_seconds,
                    issues=subset(self.review.issues),
                ),
                "priority_indices": list(range(len(indices))),
                "disputed_indices": [],
                "evidence_seconds": subset(self.evidence_seconds),
                "decisions": subset(self.decisions),
            }
        )


_GROUPS = [
    "unreadable illegible blurry blurred indistinct",
    "text writing written lettering letters font typography",
    "speech speaking delivery dialogue line phrase saying speaks",
    "audio sound volume loudness",
    "quiet inaudible muffled",
    "abrupt choppy rough jarring sudden suddenly",
    "transition cut edit jumps jump",
    "reaction response reacting reacts",
    "unnecessary unecessary redundant pointless remove uecessary",
    "slow long prolonged drags dragging lingers elongated",
    "fast quick rushed short rapid",
    "unnatural artificial robotic synthetic ai",
    "face facial faces",
    "emotion emotions expression emotional mood",
    "voiceover vo narration",
    "introduction introduce introducing introduced",
    "dark darkness dim",
    "lighting brightness light",
    "vanishes disappears missing vanished gone",
    "closeup zoom closer",
]
_ALIASES = {w: g.split()[0] for g in _GROUPS for w in g.split()}
_STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "before",
    "but",
    "by",
    "can",
    "for",
    "from",
    "he",
    "her",
    "here",
    "him",
    "his",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "just",
    "like",
    "me",
    "more",
    "my",
    "no",
    "not",
    "now",
    "of",
    "on",
    "one",
    "or",
    "out",
    "she",
    "should",
    "so",
    "some",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "they",
    "this",
    "to",
    "too",
    "very",
    "was",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
    "frame",
    "frames",
    "shot",
    "shots",
    "scene",
    "part",
    "clear",
    "unclear",
    "need",
    "needs",
    "looks",
    "look",
}


def concepts(text: str) -> set[str]:
    text = re.sub(r"close[- ]up", "closeup", text.lower())
    return {
        _ALIASES.get(word, word)
        for word in re.findall("[a-z0-9]+", text)
        if word not in _STOP
    }


def similarity(a: str, b: str) -> float:
    left, right = concepts(a), concepts(b)
    if not left or not right:
        return 0
    return len(left & right) / (len(left) * len(right)) ** 0.5


def evaluate(cut: Cut, run: Run, tolerance: float = 3) -> dict:
    if run.video != cut.video or not cut.notes:
        raise ValueError("Expected an annotated matching cut")
    issues = run.review.issues
    graph = nx.Graph()
    candidates = []
    for i, issue in enumerate(issues, 1):
        for j, note in enumerate(cut.notes, 1):
            delta = round(abs(issue.timestamp - note.time), 6)
            if delta > tolerance:
                continue
            score = similarity(issue.description, " ".join([note.text, *note.replies]))
            candidates.append(
                {
                    "issue": i,
                    "note": j,
                    "error_seconds": delta,
                    "similarity": round(score, 4),
                }
            )
            if score >= 0.40:
                graph.add_edge(
                    ("issue", i), ("note", j), weight=round(score * 10000) - delta
                )
    if run.decisions is None:
        pairs = nx.max_weight_matching(graph, maxcardinality=True)
        matches = {dict(pair)["issue"]: dict(pair)["note"] for pair in pairs}
    else:
        if len(run.decisions) != len(issues):
            raise ValueError("Provide exactly one decision per prediction")
        matches = {i: j for i, j in enumerate(run.decisions, 1) if isinstance(j, int)}
        if len(set(matches.values())) != len(matches):
            raise ValueError("Duplicate credit for one reference")
        eligible = {(c["issue"], c["note"]) for c in candidates}
        if not set(matches.items()) <= eligible:
            raise ValueError("Invalid reference or match outside tolerance")
    return {
        "video": cut.video,
        "split": cut.split,
        "primary": cut.primary,
        "notes": [n.model_dump() for n in cut.notes],
        "run": run.model_dump(),
        "candidates": candidates,
        "matches": [c for c in candidates if matches.get(c["issue"]) == c["note"]],
        "missed": [
            j for j in range(1, len(cut.notes) + 1) if j not in matches.values()
        ],
        "unmatched": [i for i in range(1, len(issues) + 1) if i not in matches],
    }


def ratio(a, b):
    return a / b if b else None


def summarize(reports: list[dict]) -> dict:
    if not reports:
        raise ValueError("No results")
    runs = [r["run"] for r in reports]
    verified = all(r["decisions"] is not None for r in runs)
    n = sum(len(r["notes"]) for r in reports)
    p = sum(len(r["review"]["issues"]) for r in runs)
    errors = [m["error_seconds"] for r in reports for m in r["matches"]]
    hits = len(errors)
    extra = sum((r["decisions"] or []).count("valid_extra") for r in runs)
    categories = Counter(
        note["category"] or "unlabeled" for r in reports for note in r["notes"]
    )
    found = Counter(
        r["notes"][m["note"] - 1]["category"] or "unlabeled"
        for r in reports
        for m in r["matches"]
    )
    total_cost = sum(r["cost_usd"] for r in runs)
    total_time = sum(r["elapsed_seconds"] for r in runs)
    return {
        "mode": "adjudicated" if verified else "provisional",
        "videos": len(runs),
        "references": n,
        "predictions": p,
        "matched": hits,
        "recall": ratio(hits, n),
        "reference_precision": ratio(hits, p),
        "reference_f1": ratio(2 * hits, p + n),
        "actionable_precision": ratio(hits + extra, p) if verified else None,
        "false_positives": p - hits - extra if verified else None,
        "mean_absolute_error_seconds": ratio(sum(errors), hits),
        "within_two_seconds": ratio(sum(e <= 2 for e in errors), hits),
        "total_cost_usd": round(total_cost, 8),
        "mean_cost_usd": total_cost / len(runs),
        "mean_elapsed_seconds": total_time / len(runs),
        "by_category": {
            k: {"matched": found[k], "references": v, "recall": found[k] / v}
            for k, v in categories.items()
        },
    }
