# AI Episode Reviewer

A tool for reviewing AI-generated microdramas. It flags potential issues in video and audio and links each finding to the moment an editor should check.

## Local development

Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run ai-episode-reviewer
```

Open [the health check](http://127.0.0.1:8000/health) to verify startup. It checks configuration locally without contacting OpenAI. Keep this process running while using the web interface.

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` for live calls. Set `TRANSCRIPTION_ENABLED=false` to skip OpenAI transcription. Clip timestamps describe the input window, so individual word timing is approximate.

Run `uv run pytest -q` and `uv run ruff check src tests` for offline checks. Tests simulate provider responses.

## Testing frontend

From another terminal with Node.js 22 or later, run the following commands.

```sh
cd frontend
npm ci
npm run dev
```

Visit [the local reviewer](http://localhost:3000). Select a video for local playback. **Start review** sends the file directly to FastAPI and incurs OpenAI charges for sampled frames. The current baseline excludes audio. Click any finding to pause the video at its timestamp. Refreshing clears the review. The local API allows one review at a time per process and has no public authentication.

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

## Offline video preprocessing

```sh
uv run python -m ai_episode_reviewer.media path/to/episode.mp4
```

Add `--details` for shot boundaries, keyframe times, normalized brightness and motion, and 250 ms audio levels in dBFS. PyAV supplies FFmpeg decoding. The CLI uses no API keys or network services.

Use `with preprocess(path_or_stream) as media:` from `ai_episode_reviewer.media` to access JPEGs and a 16 kHz mono WAV during a review. Each shot includes its first frame, an approximate midpoint and its last frame. Adjacent shots supply the before/after pair. Timestamps are seconds relative to the first video frame. Silent videos without an audio stream have no WAV. Files created by the context are removed on exit, including after exceptions. Caller-owned paths remain intact.

Local processing defaults to 256 MiB, 10 minutes, 4K pixel count and 120 fps maximum. The measured duration follows the video track, so trailing audio beyond the last frame is trimmed.

## Single-request baseline

Run `uv run python -m benchmarks.baseline` to check the three development previews offline. The baseline uses timestamped JPEGs with a maximum long edge of 512 pixels, sampling once per second or evenly spacing 180 frames on longer cuts. It receives no reference annotations. The all-note denominator includes audio feedback that this baseline cannot hear.

Adding `--live` sends those images to OpenAI GPT-6 Luna at low detail and incurs API charges. Only use it with permission to process the footage. Completed cuts are saved in `benchmarks/private/luna-baseline.json` and skipped on restart. Move that file to a new private name before changing models or prompts. Score a complete run with `uv run python -m benchmarks score benchmarks/private/luna-baseline.json`.

### Two-minute cost example

At [standard API prices](https://developers.openai.com/api/docs/pricing), one Luna pass with 125,000 input and 4,096 output tokens costs $0.014548. A targeted Terra pass with 35,000 input and 4,096 output tokens adds $0.05548. Two minutes of [transcription](https://developers.openai.com/api/docs/models/gpt-transcribe) add $0.009. The combined estimate is $0.079028. These are planning allowances. The baseline only calls Luna. Actual image token usage and extra calls can change the total.
