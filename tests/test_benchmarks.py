import json

import pytest

from benchmarks.__main__ import benchmark, inventory
from benchmarks.dataset import Cut, Note, digest, load
from benchmarks.scoring import Run, evaluate, summarize


def sample(notes, predictions, decisions=None):
    cut = Cut(
        video="a.mp4",
        split="dev",
        primary=True,
        notes=[Note(time=t, text=s, category="story") for t, s in notes],
    )
    run = Run(
        video=cut.video,
        elapsed_seconds=30,
        cost_usd=0.08,
        decisions=decisions,
        review={
            "duration_seconds": 60,
            "issues": [
                {
                    "timestamp": t,
                    "description": s,
                    "category": "story",
                    "severity": "minor",
                }
                for t, s in predictions
            ],
        },
    )
    return cut, run


def test_paraphrases_duplicates_and_tolerance():
    cut, run = sample(
        [(5, "illegible writing"), (12, "choppy transition")],
        [
            (5.5, "unreadable text"),
            (6, "blurry lettering"),
            (15.1, "rough cut"),
            (12, "missing watch"),
        ],
    )
    report = evaluate(cut, run)
    assert report["missed"] == [2]
    assert report["unmatched"] == [2, 3, 4]
    stats = summarize([report])
    assert stats["recall"] == 0.5
    assert stats["reference_precision"] == 0.25
    assert stats["reference_f1"] == pytest.approx(1 / 3)
    assert stats["mean_absolute_error_seconds"] == 0.5
    assert stats["actionable_precision"] is None
    assert stats["false_positives"] is None


def test_global_assignment():
    cut, run = sample(
        [(5, "robotic speech"), (8, "robotic speech")],
        [(5, "robotic speech"), (4, "robotic speech")],
    )
    result = evaluate(cut, run)
    assert len(result["matches"]) == 2
    assert summarize([result])["within_two_seconds"] == 0.5


def test_manual_match_and_valid_extra():
    cut, run = sample(
        [(3, "what happened to the glass?")],
        [(3, "Tumbler disappears"), (7, "Muffled dialogue"), (9, "Bad pacing")],
        [1, "valid_extra", "incorrect"],
    )
    stats = benchmark({cut.video: cut}, [run], "dev")["summary"]
    assert stats["actionable_precision"] == pytest.approx(2 / 3)
    assert stats["reference_precision"] == pytest.approx(1 / 3)
    assert stats["false_positives"] == 1
    assert stats["total_cost_usd"] == 0.08
    assert stats["mean_elapsed_seconds"] == 30


@pytest.mark.parametrize("decisions", [[1, 1], [1], [1, 2], [1, 3]])
def test_reject_invalid_decisions(decisions):
    cut, run = sample([(3, "one"), (40, "two")], [(3, "a"), (4, "b")], decisions)
    with pytest.raises(ValueError):
        evaluate(cut, run)


def test_empty_run_and_wrong_cut():
    cut, run = sample([(3, "note")], [])
    stats = summarize([evaluate(cut, run)])
    assert stats["recall"] == 0 and stats["reference_precision"] is None
    assert stats["mean_absolute_error_seconds"] is None
    for runs in ([], [run, run], [run.model_copy(update={"video": "other.mp4"})]):
        with pytest.raises(ValueError):
            benchmark({cut.video: cut}, runs, "dev")


def test_private_dataset_integrity(tmp_path):
    episode = tmp_path / "series" / "episode"
    episode.mkdir(parents=True)
    notes = [{"time": 2.1, "text": "why", "replies": ["missing ring"]}]
    versions = []
    manifest = tmp_path / "labels.json"
    labels = {}
    for i in (1, 2):
        filename = f"v{i}.mp4"
        (episode / filename).touch()
        rows = notes if i == 1 else []
        versions.append({"version": i, "video": filename, "notes": rows})
        labels[f"series/episode/{filename}"] = {
            "split": "dev",
            "primary": i == 1,
            "categories": ["continuity"] if rows else [],
            "notes_sha256": digest(rows),
        }
    (episode / "notes.json").write_text(
        json.dumps({"series": "series", "episode": "episode", "versions": versions})
    )
    manifest.write_text(json.dumps(labels))
    cuts = load(tmp_path, manifest)
    assert inventory(cuts)["notes"] == 1
    assert inventory(cuts)["annotated_cuts"] == 1
    assert cuts["series/episode/v1.mp4"].notes[0].replies == ["missing ring"]
    labels["series/episode/v2.mp4"]["split"] = "holdout"
    manifest.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="leakage"):
        load(tmp_path, manifest)
    labels["series/episode/v1.mp4"]["notes_sha256"] = "old"
    manifest.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="Stale"):
        load(tmp_path, manifest)


def test_priority_subset_preserves_adjudication_and_cost():
    cut, run = sample([(2, "detail")], [(1, "noise"), (2, "detail")], ["incorrect", 1])
    run.priority_indices = [1]
    run.evidence_seconds = [[], [1, 2]]
    subset = run.priority_only()
    assert subset.decisions == [1]
    assert subset.priority_indices == [0] and subset.evidence_seconds == [[1, 2]]
    assert len(run.review.issues) == 2
    stats = summarize([evaluate(cut, subset)])
    assert (
        stats["actionable_precision"] == 1 and stats["total_cost_usd"] == run.cost_usd
    )
    for bad in [None, [-1], [2], [0, 0], [1, 0]]:
        run.priority_indices = bad
        with pytest.raises(ValueError):
            run.priority_only()


def test_graded_review_separates_usefulness_from_reference_credit():
    from benchmarks.audit import Audit, Judgment, audit, fingerprint

    cut, run = sample(
        [(3, "subject unclear"), (6, "hold longer"), (20, "abrupt ending")],
        [
            (0, "title ambiguous"),
            (6, "wrong action"),
            (9, "real extra"),
            (10, "repeat"),
            (11, "invented"),
        ],
    )
    run.priority_indices = [0, 2]
    labels = Audit(
        video=cut.video,
        fingerprint=fingerprint(cut, run),
        judgments=[
            Judgment(kind="direct", reference=1, useful=True, reason="Same ambiguity"),
            Judgment(kind="partial", reference=2, useful=False, reason="Wrong actor"),
            Judgment(kind="extra", useful=True, reason="Additional edit"),
            Judgment(kind="duplicate", useful=False, reason="Repeats item 3"),
            Judgment(kind="unsupported", useful=False, reason="Missing evidence"),
        ],
    )
    result = audit({cut.video: cut}, [run], [labels], "dev")
    assert result["all"]["direct_recall"] == 1 / 3
    assert result["all"]["inclusive_recall"] == 2 / 3
    assert result["all"]["useful_match_recall"] == 1 / 3
    assert result["all"]["actionable_precision"] == 2 / 5
    assert result["priority"]["direct_precision"] == 1 / 2
    assert result["priority"]["actionable_precision"] == 1
    assert result["cuts"][cut.video]["unmatched_references"] == [3]
    assert run.decisions is None
    for invalid in (
        [],
        [labels, labels],
        [labels.model_copy(update={"judgments": labels.judgments[:1]})],
    ):
        with pytest.raises(ValueError):
            audit({cut.video: cut}, [run], invalid, "dev")
    for bad in (1, 3):
        labels.judgments[1].reference = bad
        with pytest.raises(ValueError):
            audit({cut.video: cut}, [run], [labels], "dev")
    labels.judgments[1].reference = 2
    run.review.issues.reverse()
    with pytest.raises(ValueError, match="Stale"):
        audit({cut.video: cut}, [run], [labels], "dev")


@pytest.mark.parametrize(
    "kind,ref,useful",
    [
        ("direct", None, True),
        ("partial", True, True),
        ("extra", 1, True),
        ("extra", None, False),
        ("duplicate", None, True),
        ("unsupported", None, True),
    ],
)
def test_invalid_graded_decisions(kind, ref, useful):
    from benchmarks.audit import Judgment

    with pytest.raises(ValueError):
        Judgment(kind=kind, reference=ref, useful=useful, reason="Some evidence")
