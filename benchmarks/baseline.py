"""Dry-run on development cuts by default. A live holdout requires both flags."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx

from ai_episode_reviewer.baseline import preview, review_preview
from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.narrative import analyze_episode, prepare
from ai_episode_reviewer.providers import Providers
from ai_episode_reviewer.schemas import Review
from ai_episode_reviewer.usage import Usage

from .dataset import MANIFEST, ROOT, Split, load
from .scoring import Run


async def run(
    output: Path,
    live: bool,
    narrative: bool = False,
    *,
    classic: bool = False,
    split: Split = "dev",
    all_cuts: bool = False,
):
    if not MANIFEST.exists():
        raise ValueError("Missing private split manifest")
    videos = [
        c.video
        for c in load().values()
        if c.split == split and (c.primary or (all_cuts and c.notes))
    ]
    if not videos:
        raise ValueError(f"No annotated videos labeled {split}")
    if live and output.exists():
        rows = json.loads(output.read_text())
    else:
        rows = []
    done = {Run.model_validate(row).video for row in rows}
    if not done.issubset(videos) or len(done) != len(rows):
        raise ValueError("Invalid previous results")
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10)) as http:
        api = Providers(Settings(), http)
        for video in videos:
            if video in done:
                continue
            start = perf_counter()
            if narrative:
                episode = prepare(ROOT / video, api.settings.transcription_enabled)
                frames, duration = episode.frames, episode.duration
                print(len(episode.dialogue), "audio clips")
            else:
                frames, duration = preview(ROOT / video)
            print(video, round(duration, 2), len(frames), flush=True)
            if not live:
                continue
            usage = Usage()
            if narrative:
                analysis = await analyze_episode(api, episode, usage, classic=classic)
                print(analysis.transcript_segments, "transcribed", analysis.warnings)
                for model in sorted({c.model for c in usage.charges}):
                    calls = [c for c in usage.charges if c.model == model]
                    print(
                        model,
                        len(calls),
                        sum(c.input_tokens for c in calls),
                        sum(c.output_tokens for c in calls),
                        float(sum(c.usd for c in calls)),
                    )
                review = Review(
                    duration_seconds=analysis.duration_seconds, issues=analysis.issues
                )
            else:
                review = await review_preview(api, frames, duration, usage)
            result = Run(
                video=video,
                review=review,
                priority_indices=analysis.priority_indices if narrative else None,
                evidence_seconds=analysis.evidence_seconds if narrative else None,
                disputed_indices=analysis.disputed_indices if narrative else None,
                elapsed_seconds=perf_counter() - start,
                cost_usd=float(usage.estimated_usd),
            )
            rows.append(result.model_dump())
            output.parent.mkdir(parents=True, exist_ok=True)
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(rows, indent=2))
            temp.replace(output)
            print(
                len(review.issues),
                round(result.elapsed_seconds, 2),
                result.cost_usd,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["dev", "holdout"],
        default="dev",
        help="Select the split to review (primary cuts by default)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send sampled frames (and enabled narrative audio) to OpenAI and incur API charges",
    )
    parser.add_argument(
        "--narrative", action="store_true", help="Run the full episode reviewer"
    )
    parser.add_argument(
        "--classic",
        action="store_true",
        help="Compare with the previous consolidation and verification pipeline",
    )
    parser.add_argument(
        "--all-cuts",
        action="store_true",
        help="Include every annotated version within the selected split",
    )
    args = parser.parse_args()
    if args.classic and not args.narrative:
        parser.error("--classic requires --narrative")
    name = "episode-review.json" if args.narrative else "luna-baseline.json"
    if args.classic:
        name = "classic-review.json"
    if args.all_cuts:
        name = "all-" + name
    if args.split == "holdout":
        name = "holdout-" + name
    asyncio.run(
        run(
            Path("benchmarks/private") / name,
            args.live,
            args.narrative,
            classic=args.classic,
            split=args.split,
            all_cuts=args.all_cuts,
        )
    )
