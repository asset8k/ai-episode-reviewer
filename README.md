# AI Episode Reviewer

Upload a vertical drama and get a first pass of timecoded editing notes. Select a finding to jump to that moment. **Compare frames** lets an editor check a suspected continuity change against the original footage.

[Approach and accuracy · one-page PDF](docs/approach-and-accuracy.pdf) · [Benchmark results and methodology](docs/benchmark.md)

## Benchmark

The reviewer matched **18 of 64 strategist notes (28.1%)** on the three development examples and **3 of 40 (7.5%)** on two held-out episodes. Across the five primary cuts it matched 21 of 104 notes (20.2%). The gap between sets makes performance on new episodes the main open question.

On the three examples, 18 of 75 suggestions matched a reference directly (24.0% precision). An AI-assisted audit judged 64 of 75 (85.3%) actionable, including edits outside the reference notes. Those judgments have not been independently validated.

Across all 12 annotated cuts, including seven alternate edits, direct recall was 27/143 (18.9%). Reviews averaged **$0.175 in estimated API usage and 174 seconds** per cut. See the [per-cut results](docs/benchmark.md#results-by-cut) for timing, costs and fallback behavior.

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/) and Node.js 22 or later. The server uses an OpenAI API key. The browser needs no credentials.

### 1. Prepare the API

From the repository root, install the dependencies and local model weights. The last command creates a configuration file only if you do not already have one.

```sh
uv sync --locked --extra analysis
uv run --extra analysis python -m ai_episode_reviewer.weights
test -f .env || cp .env.example .env
```

Set `OPENAI_API_KEY` in the root `.env`, then start FastAPI.

```sh
uv run --extra analysis ai-episode-reviewer
```

Check [API health](http://127.0.0.1:8000/health). `providers_configured` checks for a key locally. It does not test billing or model access.

### 2. Start the web app

In a second terminal, from the repository root, run

```sh
cd frontend
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000), choose a video, and select **Start review**. This calls paid OpenAI APIs. Use an H.264 MP4 for broad browser playback support. The server accepts up to 256 MiB, 10 minutes, 4K pixel count and 120 fps. The full short-episode pipeline targets cuts up to three minutes with 5–120 selected shots.

### 3. Inspect a cut

**All** includes every finding. **Priority** narrows the list to selected high-impact visual edits. A finding includes its timestamp, category, severity and proposed fix. Audio findings start playback inspection slightly before the flagged words. Refreshing clears the review.

## How it works

1. **Measure the edit locally.** PyAV decodes the upload. Scene detection finds cuts. OpenCV measures motion, repeated compositions and brief changes that reverse within five frames. The reviewer samples up to 180 timeline images and builds additional crops and strips where detail matters.
2. **Compare shots.** YuNet and SFace suggest recurring faces. MediaPipe measures facial movement. These signals help choose evidence. A face match alone cannot establish a continuity error or an emotion.
3. **Listen separately.** Silero detects speech. GPT Transcribe supplies timed dialogue. An audio pass checks selected excerpts for delivery and mix. A transcript alone cannot establish how a line sounds.
4. **Review in context.** Luna and Terra examine overlapping sequences for staging, pacing, appearance and visual defects. Final checks revisit earlier shots, compare suggestions against the footage and reject invalid shot IDs or timing claims. Remaining budget can fund independent checks for missed reactions, viewpoint and mobile readability.
5. **Return inspectable notes.** The backend merges related suggestions and preserves the supporting timestamps. Local checks can also flag long holds or difficult-to-read rapid cuts. An editor makes the final call.

Longer or unusually sparse or dense cuts use a simpler consolidation and verification path. The app uses the uploaded episode alone. It has no previous-episode character history and does not measure lip sync.

## Configuration and data handling

- The browser posts the raw file directly to FastAPI at `POST /review/jobs`, then polls for a result. Job results live in memory for 30 minutes and are lost on backend restart. Set `NEXT_PUBLIC_API_URL` in the frontend to change the default `http://127.0.0.1:8000`. Local CORS allows localhost and 127.0.0.1 on port 3000.
- The backend removes the temporary upload and extracted files before sending sampled images, derived text and enabled audio excerpts to OpenAI. The app has no database. Only upload footage you can share with that provider.
- Set `TRANSCRIPTION_ENABLED=false` to exclude audio from provider requests. Set `AUDIO_REVIEW_ENABLED=false` to keep transcription and skip the listening pass. Restart the backend after changing settings.
- The server estimates a $0.20 review budget using configured rates, reported tokens and transcribed audio duration. It reserves for pending calls and full output allowances. This is an application estimate, not a provider billing guarantee. Hosting is excluded. See [usage.py](src/ai_episode_reviewer/usage.py).
- The public demo does not need a login. It admits one review at a time and allows up to five paid review starts per 24 hours per running backend instance. That limit resets when the instance restarts and is not an account-wide spending cap.
- Weights are downloaded once and verified by SHA-256. Set `REVIEW_MODEL_DIR` to override `.models/`. For the weight sources and exact revisions see [weights.py](src/ai_episode_reviewer/weights.py).

## Verification

The backend tests use simulated provider responses. They require neither a paid request nor the private dataset.

```sh
uv run --extra analysis pytest -q
uv run --extra analysis ruff check src tests benchmarks
cd frontend
npm run typecheck
npm run build
```

The private videos, strategist annotations, original task brief, raw predictions, review judgments and API keys are excluded from Git. See [evaluation instructions](docs/evaluation.md) for the private benchmark workflow.
