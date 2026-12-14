# AI Episode Reviewer

A tool for reviewing AI-generated microdramas. It flags potential visual and editorial issues and links each finding to the moment an editor should check.

## Local development

Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --extra analysis
uv run --extra analysis python -m ai_episode_reviewer.weights
uv run --extra analysis ai-episode-reviewer
```

Open [the health check](http://127.0.0.1:8000/health) to verify startup. It checks configuration locally without contacting OpenAI. Keep this process running while using the web interface.

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` for live calls. Transcription and the separate listening pass are enabled by default. Set `TRANSCRIPTION_ENABLED=false` and restart the API to exclude all audio from OpenAI requests. For transcription alone, set `AUDIO_REVIEW_ENABLED=false`.

Run `uv run --extra analysis pytest -q` and `uv run --extra analysis ruff check src tests` for offline checks. Tests simulate provider responses.

## Testing frontend

From another terminal with Node.js 22 or later, run the following commands.

```sh
cd frontend
npm ci
npm run dev
```

Visit [the local reviewer](http://localhost:3000). Select a video for local playback. **Start review** sends the file directly to FastAPI and incurs OpenAI charges for reviewing sampled frames and processing audio when enabled. Click a visual finding to pause at its timestamp. Audio findings include up to 0.45 seconds of lead-in when seeking. Refreshing clears the review. The local API allows one review at a time per process and has no public authentication.

For a production build check run `npm run build`. With the API and UI running, `node tests/smoke.mjs /absolute/path/to/clip.mp4` runs a Chrome test with mocked review results. Use a playable H.264 video longer than three seconds. The test writes screenshots to the ignored `tmp/ui` directory.

## Offline benchmark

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

## Local computer vision and speech detection

The setup command installs [YuNet and SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models), [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and [Silero VAD](https://github.com/snakers4/silero-vad). Downloads are pinned and verified with SHA-256. The default destination is the ignored `.models/` directory. Set the environment variable `REVIEW_MODEL_DIR` to use another directory. For deployment, install at build time. No weights are fetched during requests. The base installation without `--extra analysis` runs without MediaPipe and Silero. Use uv to retain a single headless OpenCV installation.

The reviewer selects up to 180 timeline images, prioritizing shot midpoints and then adjacent pairs around changes in brightness and motion. Optical flow measures movement after subtracting overall translation. SSIM suggests recurring compositions and marks consecutive similar views with their combined duration. YuNet estimates face size and SFace suggests earlier single-face views. Face vectors stay local to the current review.

For cuts with at least five selected shots, the reviewer can also build extra images from the source frames.

- A chronological grid of up to six samples per shot shows the beginning, middle, end and moments near peak motion. The staging pass sees the grid. The pacing pass uses one image per shot so the extra frames do not look like edits.
- A rolling buffer of five consecutive thumbnails looks for localized changes that immediately reverse. The buffer resets at each cut and discounts changes in overall brightness. Up to eight of these strips can reach the visual reviewer. A confirmed defect links to the center frame and keeps all five timestamps for comparison.
- A separate CPU process measures changes in brows, smile and jaw movement on selected single-face shots. The story pass gets numerical ranges, which cannot establish an emotion. A failed worker leaves the rest of the review available.
- The reviewer can compare up to seven face and wardrobe pairs, eight close facial pairs and five scene or prop pairs. Relative contrast on aligned faces and localized image changes help select regions to inspect. It also keeps up to eight detailed views of text or props, with space for up to four possible captions. These measurements guide inspection. Only the reviewer can diagnose a defect.

Run `uv run python -m benchmarks.vision` with the private split manifest to measure development cuts without API calls. The process peak includes all cuts so far. The one-request baseline below remains separate for comparison.

## Dialogue and story review

FastAPI removes the temporary upload and extracted files before making provider calls. When enabled, the backend sends 16 kHz mono WAV clips to GPT Transcribe, favoring quiet moments and shot changes about 3.5 seconds apart and skipping effectively silent clips. Each line appears beside the image nearest the center of its interval. Timestamps are approximate. Transcripts alone cannot establish vocal delivery, pronunciation or lip sync.

### Review pipeline

For cuts up to three minutes with 5–120 selected shots, the reviewer works in four stages.

1. **Propose edits.** GPT-6 Luna builds a summary from up to 30 evenly spaced shot midpoints. Independent readers examine direction, pacing, continuity, rendering, viewpoint and the frames around cuts. Each visual suggestion must point to a real sample.
2. **Review sequences.** A lead editor checks each sequence against the footage, motion samples, detailed inserts and timed dialogue. Each shot belongs to one sequence, with neighboring shots shown for context. Luna also reviews the whole cut and shorter sections for omissions and contradictions. These extra opinions cannot publish or remove findings on their own.
3. **Verify the main review.** GPT-6.1 Terra checks windows of up to 20 shots, starting with the opening and ending. Each window includes the earlier views needed to judge its candidates. Terra can reject, keep or rewrite a note and recover overlooked issues even when the first editor found none. If a final check fails or cannot fit the budget, the earlier lead review survives for that section and the response includes a warning.
4. **Check for omissions when budget allows.** Terra reads the story and performances without seeing earlier suggestions. A separate visual pass examines paired crops and five-frame strips. Terra checks the proposals in sequences of up to 14 shots with adjacent views and dialogue. It can also add a missed fix supported by a second shot. An optional pass checks short reactions, viewpoint and text readability on a phone. If funds remain, Terra revisits up to two continuous sequences with rapid reactions or unclear viewpoints. Local timing checks can flag quick cuts from a single face to a group during dialogue and short, fast-moving inserts that the pacing reader found obscured. These suggestions include source frames and can misread intentional edits. New findings go into All. The main review and its Priority selections are preserved.

The backend checks IDs, support frames and duration claims before mapping findings to timestamps. Physical changes require an earlier view and an independent continuity or appearance nomination. Distinct fixes can share a shot. A local timing check can suggest trimming up to three low-motion holds of at least three seconds between dialogue intervals. Intentional pauses or gaps in transcription can mislead this check.

With the analysis extra installed, Silero helps select speech locally. Short cuts also include non-silent windows with low speech confidence. The listener selects up to 38 transcribed intervals totaling at most 104 seconds. It restores entrances, pauses and replies from the original recording, for up to 116 seconds including context. A single GPT-6.3 Astra request assesses vocal delivery and mix with an estimated allowance of $0.052. It requires at least two transcript intervals. Only this pass can publish audio findings. Phrase offsets are approximate and a unique quoted phrase can correct an offset that clearly disagrees with the transcript. The app does not check lip sync.

Cuts outside the short-review range use the earlier consolidation and frame verification pipeline. A failed optional check preserves the previous results where possible. If all primary review windows or all lead editor windows fail, the API returns an error.

- **All** opens by default and includes audio. Choose a finding to pause playback, then use **Compare frames** to inspect the supporting views.
- **Priority** is a subset of the visual edits selected for impact. It can miss relevant issues. The ordering of both lists follows the timeline.
- **Needs review** and **Unchecked** apply to the earlier verification pipeline. They indicate conflicting decisions and missing verification, respectively.

### Benchmark candidate

The hybrid keeps Phase 8.95 and restores a targeted version of Phase 8.8's playback and short-shot checks. On the three development cuts it returned 81 findings. Direct recall was 17/64 (26.6%), recall including partial matches was 20/64 (31.3%), direct precision was 17/81 (21.0%) and actionable precision was 69/81 (85.2%). Estimated API cost averaged $0.187 and peaked at $0.191.

This was a staged replay of the Phase 8.95 development reviews with new playback calls and local timing checks. Identical findings kept their judgments. All four additional direct matches came from one cut. Phase 8.8 had higher inclusive recall and direct precision. These unblinded results informed selection and do not establish performance on unseen episodes.

### Paired development check

Three development cuts contained 64 reference notes. Both versions shared the same initial model responses, transcripts and judgments for identical findings. The new checks ran in stages using the remaining budget. Each finding was checked against the footage using the one-to-one, ±3 second rule above. The evaluation was unblinded and the cuts informed development. Neither held-out episode contributed to these results.

| Metric across all findings | Phase 8.9 | Phase 8.95 |
| --- | ---: | ---: |
| Findings returned | 59 | 76 |
| Direct recall | 10/64 (15.6%) | 13/64 (20.3%) |
| Recall with useful partial matches | 11/64 (17.2%) | 16/64 (25.0%) |
| Direct reference precision | 10/59 (16.9%) | 13/76 (17.1%) |
| Actionable precision including useful extra edits | 51/59 (86.4%) | 64/76 (84.2%) |
| Unsupported or duplicate findings | 8 | 12 |
| Mean estimated API cost | $0.145 | $0.182 |

The additional checks found three more direct matches across two cuts, two partial matches and eight other useful edits. They also added four unsupported findings. The paired images and five-frame strips yielded no confirmed defects on these cuts. The mobile check fit the budget on one cut. The highest estimated cost was $0.190 per review. Discarded experiments reduced the budget available during testing and are excluded from the table. A fresh run may fit different checks.

### Historical development results

An earlier run on the same cuts achieved higher direct recall and direct precision than the paired check above. It used different initial model responses and review logic. The paired check measures the effect of the additional checks on Phase 8.9 only.

| Metric | Earlier review | Phase 8.8 |
| --- | ---: | ---: |
| Findings returned | 162 | 68 |
| Direct recall | 12/64 (18.8%) | 16/64 (25.0%) |
| Recall with useful partial matches | 20/64 (31.3%) | 24/64 (37.5%) |
| Direct reference precision | 12/162 (7.4%) | 16/68 (23.5%) |
| Actionable precision including useful extra edits | 57/162 (35.2%) | 53/68 (77.9%) |
| Unsupported or duplicate findings | 103 | 15 |
| Mean estimated API cost | $0.106 | $0.153 |
| Mean measured stage time | 100 s | 156 s |

Phase 8.8 caught four more reference issues directly and returned four fewer useful edits overall. All four net direct gains came from one cut. The other two had unchanged direct counts. Voice delivery, subtle appearance changes and continuity across episodes remain difficult. The final list was assembled by replaying saved model responses through the production checks. Times sum the measured stages, excluding repeated preprocessing for replay. Costs exclude discarded experiments and hosting.

### Reproducing a review

Run `uv run --extra analysis python -m benchmarks.baseline --narrative` to prepare development cuts offline. Adding `--live` incurs OpenAI charges and saves results in `benchmarks/private/episode-review.json`. The run includes chronological findings, zero-based priority and disputed indices, and frame timestamps in the same order as the findings. Completed cuts are skipped on restart. Move previous results to another private filename before changing configurations. Add `--classic` with `--narrative` to compare the previous review architecture under the current model and cost settings. It uses a separate `classic-review.json` file.

For a separate holdout run, add `--split holdout` to the narrative command. This writes live results to `benchmarks/private/holdout-episode-review.json`. The default is an offline dry run. Use the same split flag for scoring, judgment templates and audits.

With a frozen pre-verification run at `benchmarks/private/specialists.json`, run `uv run python -m benchmarks.verify` to check the development split and sampled timestamps offline. Adding `--live` replays only the verification requests and writes `benchmarks/private/verified.json`. Costs and times combine the saved run with its verification pass, excluding repeated preprocessing.

Score a run with `uv run python -m benchmarks score benchmarks/private/episode-review.json`. Add `--priority-only` to evaluate the shortlist separately. This preserves full episode costs and time while filtering the findings and any manual judgments together.

## Offline video preprocessing

```sh
uv run python -m ai_episode_reviewer.media path/to/episode.mp4
```

Add `--details` for shot boundaries, keyframe times, normalized brightness and motion, and 250 ms audio levels in dBFS. PyAV supplies FFmpeg decoding. The CLI uses no API keys or network services.

Use `with preprocess(path_or_stream) as media:` from `ai_episode_reviewer.media` to access JPEGs and a 16 kHz mono WAV during a review. Each shot includes its first frame, an approximate midpoint, its last frame and up to three more samples around peak motion. Adjacent shots supply the before/after pair. Timestamps are seconds relative to the first video frame. Silent videos without an audio stream have no WAV. Files created by the context are removed on exit, including after exceptions. Caller-owned paths remain intact.

Local processing defaults to 256 MiB, 10 minutes, 4K pixel count and 120 fps maximum. The measured duration follows the video track, so trailing audio beyond the last frame is trimmed.

## Single-request baseline

Run `uv run python -m benchmarks.baseline` to check the three development previews offline. The baseline uses timestamped JPEGs with a maximum long edge of 512 pixels, sampling once per second or evenly spacing 180 frames on longer cuts. It receives no reference annotations. The all-note denominator includes audio feedback that this baseline cannot hear.

Adding `--live` sends those images to OpenAI GPT-6 Luna at low detail and incurs API charges. Only use it with permission to process the footage. Completed cuts are saved in `benchmarks/private/luna-baseline.json` and skipped on restart. Move that file to a new private name before changing models or prompts. Score a complete run with `uv run python -m benchmarks score benchmarks/private/luna-baseline.json`.

## Estimating review cost

The reviewer estimates cost from reported input and output tokens and successfully transcribed audio duration. Images can be billed multiple times across passes. The per-review estimate is limited to $0.20, including $0.002 of headroom. Before sending a request the backend reserves a padded input estimate and the full output allowance. Pending calls and calls with unconfirmed usage reduce the remaining budget. The API returns only confirmed usage in `cost_usd`. The reviewer protects funds for verification, runs up to two final checks at a time and recalculates what it can afford after each batch. The configured rates live in `src/ai_episode_reviewer/usage.py`. Compare them with [OpenAI pricing](https://developers.openai.com/api/docs/pricing) before estimating deployment costs. Reported costs exclude hosting. Actual charges can vary with duration, shot count, output and incomplete requests. There is no hard billing cap.
