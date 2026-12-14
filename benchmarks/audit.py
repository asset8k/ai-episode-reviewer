"""Grade frozen reviews offline. Keep editorial usefulness separate from reference overlap."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, StrictBool, StrictInt, TypeAdapter, model_validator

from ai_episode_reviewer.schemas import Schema

from .__main__ import benchmark
from .dataset import Cut, Split, digest, load
from .scoring import Run, ratio


class Judgment(Schema):
    kind: Literal["direct", "partial", "extra", "duplicate", "unsupported"]
    reference: StrictInt | None = Field(default=None, ge=1)
    useful: StrictBool
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_grade(self) -> Self:
        if (self.reference is not None) != (self.kind in {"direct", "partial"}):
            raise ValueError("Only direct and partial matches require a reference")
        if self.kind == "extra" and not self.useful:
            raise ValueError("Extra edits must be useful")
        if self.kind in {"duplicate", "unsupported"} and self.useful:
            raise ValueError("Repeated and unsupported edits cannot earn credit")
        return self


class Audit(Schema):
    video: str
    fingerprint: str
    judgments: list[Judgment]


def fingerprint(cut: Cut, run: Run) -> str:
    """Prevent silent reuse after findings, ordering, flags or references change."""
    return digest([cut.model_dump(), run.model_dump(exclude={"decisions"})])


def metrics(grades: list[Judgment], references: int) -> dict:
    counts = Counter(g.kind for g in grades)
    useful = sum(g.useful for g in grades)
    useful_matches = sum(g.useful and g.reference is not None for g in grades)
    return {
        "predictions": len(grades),
        "references": references,
        **{
            kind: counts[kind]
            for kind in ("direct", "partial", "extra", "duplicate", "unsupported")
        },
        "useful": useful,
        "useful_matches": useful_matches,
        "direct_recall": ratio(counts["direct"], references),
        "inclusive_recall": ratio(counts["direct"] + counts["partial"], references),
        "useful_match_recall": ratio(useful_matches, references),
        "direct_precision": ratio(counts["direct"], len(grades)),
        "actionable_precision": ratio(useful, len(grades)),
    }


def audit(
    cuts: dict[str, Cut],
    runs: list[Run],
    labels: list[Audit],
    split: Split,
    *,
    all_cuts: bool = False,
) -> dict:
    by_video = {row.video: row for row in labels}
    if len(by_video) != len(labels) or set(by_video) != {r.video for r in runs}:
        raise ValueError("Expected one audit per run")
    matched = []
    all_grades = []
    priority = []
    by_cut = {}
    for run in runs:
        cut = cuts[run.video]
        row = by_video[run.video]
        if row.fingerprint != fingerprint(cut, run):
            raise ValueError(f"Stale judgments for {run.video}")
        grades = row.judgments
        if len(grades) != len(run.review.issues):
            raise ValueError("Provide one judgment per finding")
        run.priority_only()  # Validate index alignment before indexing the grades.
        top = [grades[i] for i in run.priority_indices]
        priority.extend(top)
        all_grades.extend(grades)
        by_cut[run.video] = {
            "all": metrics(grades, len(cut.notes)),
            "priority": metrics(top, len(cut.notes)),
        }
        # Reuse the original one-to-one assignment and timing checks. The binary
        # scorer does not know whether a partial match suggests a usable edit.
        decisions = [g.reference or "incorrect" for g in grades]
        matched.append(run.model_copy(update={"decisions": decisions}))
    validated = benchmark(cuts, matched, split, all_cuts)
    for record in validated["cuts"]:
        by_cut[record["video"]]["unmatched_references"] = record["missed"]
    n = validated["summary"]["references"]
    return {
        "split": split,
        "tolerance_seconds": validated["tolerance_seconds"],
        "all": metrics(all_grades, n),
        "priority": metrics(priority, n),
        "cuts": by_cut,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("labels", type=Path, nargs="?")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument(
        "--all-cuts", action="store_true", help="Include annotated alternate cuts"
    )
    args = parser.parse_args()
    try:
        cuts = load()
        runs = TypeAdapter(list[Run]).validate_json(args.predictions.read_bytes())
        if args.labels:
            labels = TypeAdapter(list[Audit]).validate_json(args.labels.read_bytes())
            result = audit(cuts, runs, labels, args.split, all_cuts=args.all_cuts)
        else:
            # Supply an ungraded template in prediction order for a new assessment.
            benchmark(cuts, runs, args.split, args.all_cuts)
            result = [
                {
                    "video": run.video,
                    "fingerprint": fingerprint(cuts[run.video], run),
                    "judgments": [
                        {"kind": None, "reference": None, "useful": None, "reason": ""}
                        for _ in run.review.issues
                    ],
                }
                for run in runs
            ]
        print(json.dumps(result, indent=2))
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
