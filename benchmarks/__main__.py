import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import TypeAdapter

from .dataset import MANIFEST, ROOT, load
from .scoring import Run, evaluate, summarize

RESULTS = Path("benchmarks/results")


def benchmark(cuts, runs, split, all_cuts=False):
    selected = {
        key
        for key, cut in cuts.items()
        if cut.split == split and cut.notes and (all_cuts or cut.primary)
    }
    if len(runs) != len(selected) or {run.video for run in runs} != selected:
        raise ValueError(
            f"Expected exactly one run for each selected cut: {sorted(selected)}"
        )
    if len({r.decisions is None for r in runs}) > 1:
        raise ValueError("Cannot mix provisional and adjudicated runs")
    reports = [evaluate(cuts[run.video], run) for run in runs]
    for report in reports:
        report["metrics"] = summarize([report])
    return {
        "split": split,
        "all_cuts": all_cuts,
        "tolerance_seconds": 3,
        "summary": summarize(reports),
        "cuts": reports,
    }


def inventory(cuts):
    return {
        "videos": len(cuts),
        "episodes": len({Path(c.video).parent for c in cuts.values()}),
        "annotated_cuts": sum(bool(c.notes) for c in cuts.values()),
        "notes": sum(len(c.notes) for c in cuts.values()),
        "categories": dict(
            Counter(n.category or "unlabeled" for c in cuts.values() for n in c.notes)
        ),
        "primary": {
            s: {k: len(c.notes) for k, c in cuts.items() if c.split == s and c.primary}
            for s in ("dev", "holdout")
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Offline evaluation of timecoded reviews"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("inventory")
    score = actions.add_parser("score")
    score.add_argument("predictions", type=Path)
    score.add_argument("--split", choices=["dev", "holdout"], default="dev")
    score.add_argument("--all-cuts", action="store_true")
    score.add_argument(
        "--priority-only",
        action="store_true",
        help="Score only the selected priority findings",
    )
    args = parser.parse_args()
    try:
        if args.manifest != MANIFEST and not args.manifest.is_file():
            raise ValueError("Requested manifest not found")
        cuts = load(args.root, args.manifest)
        if args.action == "inventory":
            print(json.dumps(inventory(cuts), indent=2))
            return
        runs = TypeAdapter(list[Run]).validate_json(args.predictions.read_bytes())
        if args.priority_only:
            runs = [r.priority_only() for r in runs]
        result = benchmark(cuts, runs, args.split, args.all_cuts)
        result["priority_only"] = args.priority_only
        RESULTS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = RESULTS / f"{args.split}-{stamp}.json"
        with path.open("x") as output:
            json.dump(result, output, indent=2)
        print(json.dumps(result["summary"], indent=2))
        print(f"Saved {path}")
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
