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

Visit [the local reviewer](http://localhost:3000). Select a video for local playback. **Start review** sends the file directly to FastAPI and incurs OpenAI charges for reviewing sampled frames and processing audio when enabled. Click any finding to pause the video at its timestamp. Refreshing clears the review. The local API allows one review at a time per process and has no public authentication.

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

## Local computer vision and speech detection

The setup command installs [YuNet and SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models), [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and [Silero VAD](https://github.com/snakers4/silero-vad). Downloads are pinned and verified with SHA-256. The default destination is the ignored `.models/` directory. Set the environment variable `REVIEW_MODEL_DIR` to use another directory. For deployment, install at build time. No weights are fetched during requests. The base installation without `--extra analysis` runs without MediaPipe and Silero. Use uv to retain a single headless OpenCV installation.

The reviewer selects up to 180 timeline images, prioritizing shot midpoints and then adjacent pairs around changes in brightness and motion. Optical flow measures movement after subtracting overall translation. SSIM suggests recurring compositions. YuNet estimates face size and SFace suggests earlier single-face views. Face vectors stay local to the current review.

For cuts with at least five selected shots, the reviewer can also build extra images from the source frames.

- A chronological grid of up to six samples per shot shows the beginning, middle, end and moments near peak motion. The staging pass sees the grid. The pacing pass uses one image per shot so the extra frames do not look like edits.
- A separate CPU process measures changes in brows, smile and jaw movement on selected single-face shots. The story pass gets numerical ranges, which cannot establish an emotion. A failed worker leaves the rest of the review available.
- Up to nine face and wardrobe comparisons and five scene and prop comparisons show paired crops at higher detail. Terra or Luna checks them for continuity issues. The verifier also gets the two original views when checking these claims.

Run `uv run python -m benchmarks.vision` with the private split manifest to measure development cuts without API calls. The process peak includes all cuts so far. The one-request baseline below remains separate for comparison.

## Dialogue and story review

FastAPI removes the temporary upload and extracted files before making provider calls. When enabled, the backend sends 16 kHz mono WAV clips to GPT Transcribe, favoring quiet moments and shot changes about 3.5 seconds apart and skipping effectively silent clips. Each line appears beside the image nearest the center of its interval. Timestamps are approximate. Transcripts alone cannot establish vocal delivery, pronunciation or lip sync.

GPT-6 Luna builds a compact episode reference. The following passes review the timeline independently.

- GPT-6.1 Terra checks motivation, visible reactions, blocking and payoff. Each request covers up to 24 shot midpoints, with adjacent shots for context. Episodes longer than 180 seconds or with more than 96 selected midpoints use Luna for this pass to limit cost.
- For five or more selected shots, Luna checks viewpoint, geography and dialogue against nearby action without seeing the episode summary.
- Luna checks rhythm and composition in roughly 12-second sequences.
- Luna compares characters, props and geography over longer overlapping sequences.
- Luna inspects images for rendering defects in a separate pass.

Visual findings must cite a sampled frame in the target interval. The API reports incomplete coverage and returns an error if every review pass fails. The transcript and internal summary stay out of the response.

With the analysis extra and weights installed, Silero detects speech locally and trims long silences around each clip. If unavailable, the reviewer uses untrimmed windows. The listening pass uses word density, volume, pitch variation and pauses to select up to 22 transcribed excerpts totaling at most 68 seconds, favoring neighboring lines. Music and other voices can bias these cues. They guide selection only. One GPT-6.3 Astra call checks audible delivery when at least two transcripts and enough estimated budget remain. Audio findings appear in **All** and link to the start of the clip. This pass does not check lip sync.

## Frame verification

Luna consolidates duplicate suggestions and creates a preliminary shortlist. A separate Luna request checks each group of up to eight notes against up to 32 sampled images, including the target frame and neighboring shots. It sees nearby transcript intervals to check dialogue-dependent claims. It receives no raw audio, reference annotations or original ranking. Changes in character appearance or continuity need at least two cited views to reach Priority. It cannot establish vocal delivery or verify what happened between samples.

For episodes up to three minutes with 5–96 selected shot midpoints, a final editor sees the entire sequence at one image per shot. It selects up to six existing edits with frame evidence and can propose up to ten overlooked problems. Those additions receive their own frame checks and may also reach Priority. The editor uses Terra if the cost estimate allows it, otherwise Luna. If neither fits the remaining budget, the initial review stands.

When time and shot counts meet the same limits and budget remains, two additional reviews inspect contact sheets for viewpoint, titles, acting and effects. These passes can use transcripts from non-silent windows the speech detector skipped. Only additional findings with a successful frame check are included.

- **Priority** shows the strongest supported edits. Same-category suggestions that rely on a subset of the same comparison frames share one Priority slot. Select a finding to pause playback, then choose a time under **Compare frames** to inspect the cited views.
- **All** includes lower-priority suggestions. **Needs review** means the preliminary shortlist and the frame check disagreed. Other rejected suggestions are removed.
- **Unchecked** means the check failed, cited invalid evidence, or exceeded the verification allowance. These notes remain outside Priority. When there are no priority suggestions the app shows the complete remaining list.

The backend requires each decision to cite its target and limits the UI to timestamps from the supplied frames. This validates references but cannot establish that the model interpreted the image correctly. Each verification round allows up to 12 groups, reserving an estimated $0.0025 each from the remaining $0.12 target. Actual usage can exceed the estimate, particularly on longer cuts.

### Reproducing a review

Run `uv run --extra analysis python -m benchmarks.baseline --narrative` to prepare development cuts offline. Adding `--live` incurs OpenAI charges and saves results in `benchmarks/private/episode-review.json`. The run includes chronological findings, zero-based priority and disputed indices, and frame timestamps in the same order as the findings. Completed cuts are skipped on restart. Move previous results to another private filename before changing configurations.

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

The reviewer estimates cost from reported input and output tokens and successfully transcribed audio duration. Images can be billed multiple times across passes. The default review targets $0.12 per short episode. It routes some checks to Luna when Terra would leave too little for verification and can skip optional passes. The configured rates live in `src/ai_episode_reviewer/usage.py`. Compare them with [OpenAI pricing](https://developers.openai.com/api/docs/pricing) before estimating deployment costs. Reported costs exclude hosting. Actual charges can vary with duration, shot count, output and incomplete requests. There is no hard billing cap.
