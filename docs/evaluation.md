# Offline benchmark

Run `uv run python -m benchmarks inventory` from the repository root. The local dataset contains one notes.json per episode alongside its numbered videos. The optional private file `benchmarks/private/labels.json` assigns categories, primary cuts and episode-level splits. Without it, all annotated cuts are development cuts and categories are unlabeled. No dataset or provider key is required for the unit tests.

Place a JSON array in `benchmarks/private/run.json` with one record per selected cut. Use each relative video path printed by inventory. Example with synthetic data:

```json
[{
  "video": "Series/Episode 01/v1.mp4",
  "review": {
    "duration_seconds": 90,
    "issues": [
      {"timestamp": 12.4, "category": "continuity", "description": "The cup disappears between shots.", "severity": "minor"}
    ]
  },
  "elapsed_seconds": 45,
  "cost_usd": 0.06
}]
```

Run `uv run python -m benchmarks score benchmarks/private/run.json`. Use `--split holdout` for the held-out episodes or `--all-cuts` to include alternate annotated cuts within a split. Unannotated cuts are excluded. Results are saved under `benchmarks/results/`. Keep both directories private.

Provisional matching considers notes within ±3 seconds, normalizes synonyms and scores token overlap by cosine similarity. A maximum-cardinality matching at a 0.40 threshold breaks ties using similarity and timing. These suggestions can miss paraphrases or confuse different issues.

For final evaluation, inspect the footage and candidate pairs. Add a `decisions` array to every run record and score again. In prediction order, enter a one-based note number for the same issue, `"valid_extra"` for a useful independent finding, or `"incorrect"` for an error or duplicate. Each reference can count once. A valid extra improves actionable precision and earns no reference recall credit. Reference F1 uses reference precision. Timing metrics use matched pairs only. Undefined metrics are null. Summary ratios pool counts across cuts.

### Auditing a full review

For a frozen run with Priority indices, generate a private judgment template and fill it in after checking the footage and audio. Run the second command to score it. Choose a fresh filename for each template to avoid overwriting prior judgments.

```sh
uv run --extra analysis python -m benchmarks.audit benchmarks/private/run.json > benchmarks/private/judgments.json
uv run --extra analysis python -m benchmarks.audit benchmarks/private/run.json benchmarks/private/judgments.json
```

Use one judgment per finding, in prediction order. Set `kind` to `direct` for the same editorial problem, `partial` for a related problem with a different emphasis, `extra` for a distinct useful edit, `duplicate` for a repeated suggestion or `unsupported` for a mistaken or speculative claim. Set `reference` to a one-based note number for direct and partial matches only. Use null otherwise. Record a short `reason` and a boolean `useful` based on whether an editor can act on the finding as written.

The audit checks that the run and references still match the template, enforces the three-second window and counts each reference once. It reports direct recall, recall including partial matches, and recall counting only useful matches. Direct precision measures agreement with the references. Actionable precision counts all useful edits including extras. Each ratio is reported separately for All and Priority. The audit uses local files and makes no API calls.

### Reproducing a review

Run `uv run --extra analysis python -m benchmarks.baseline --narrative` to prepare development cuts offline. Adding `--live` incurs OpenAI charges and saves results in `benchmarks/private/episode-review.json`. The run includes chronological findings, zero-based priority and disputed indices, and frame timestamps in the same order as the findings. Completed cuts are skipped on restart. Move previous results to another private filename before changing configurations. Add `--classic` with `--narrative` to compare the previous review architecture under the current model and cost settings. It uses a separate `classic-review.json` file.

For a separate holdout run, add `--split holdout` to the narrative command. This writes live results to `benchmarks/private/holdout-episode-review.json`. The default is an offline dry run. Use the same split flag for scoring, judgment templates and audits.

With a frozen pre-verification run at `benchmarks/private/specialists.json`, run `uv run python -m benchmarks.verify` to check the development split and sampled timestamps offline. Adding `--live` replays only the verification requests and writes `benchmarks/private/verified.json`. Costs and times combine the saved run with its verification pass, excluding repeated preprocessing.

Score a run with `uv run python -m benchmarks score benchmarks/private/episode-review.json`. Add `--priority-only` to evaluate the shortlist separately. This preserves full episode costs and time while filtering the findings and any manual judgments together.

## Reproduce the full evaluation

The final benchmark used one fresh full review per annotated version. To reproduce that scope, prepare the local manifest and weights, then dry-run both splits. The commands below make no paid calls.

```sh
uv run --extra analysis python -m benchmarks.baseline --narrative --all-cuts --split dev
uv run --extra analysis python -m benchmarks.baseline --narrative --all-cuts --split holdout
```

Adding `--live` sends the selected samples to OpenAI and incurs charges. These runs write to separate files under `benchmarks/private/` named `all-episode-review.json` and `holdout-all-episode-review.json`. Use a clean output location for a new evaluation. Keep the unmodified run files so fingerprints remain valid.

Generate a separate template for each split. Replace each template’s blank judgments with evidence-based decisions before running the second command. For the development set use the following commands. For the held-out set, use the holdout filename, a separate labels path and `--split holdout` on both commands.

```sh
uv run --extra analysis python -m benchmarks.audit benchmarks/private/all-episode-review.json --split dev --all-cuts > benchmarks/private/dev-template.json
uv run --extra analysis python -m benchmarks.audit benchmarks/private/all-episode-review.json benchmarks/private/dev-template.json --split dev --all-cuts
```

The first command overwrites the template path. Choose a fresh path each time. To calculate the primary-only subset of the same run, filter the saved predictions and labels by the manifest’s primary video paths, then audit those files without `--all-cuts`. Do not run inference again for subset scores. Model outputs and timing may vary across runs.
