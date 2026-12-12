"""Dry-run by default. Only the explicitly labeled development cuts may be sent."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx

from ai_episode_reviewer.baseline import preview, review_preview
from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.providers import Providers
from ai_episode_reviewer.usage import Usage

from .dataset import MANIFEST, ROOT, load
from .scoring import Run


async def run(output: Path, live: bool):
    if not MANIFEST.exists():
        raise ValueError("Missing private split manifest")
    videos = [c.video for c in load().values() if c.primary and c.split == "dev"]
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
            frames, duration = preview(ROOT / video)
            print(video, round(duration, 2), len(frames), flush=True)
            if not live:
                continue
            usage = Usage()
            review = await review_preview(api, frames, duration, usage)
            result = Run(
                video=video,
                review=review,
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
                usage.charges,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send timestamped frames to OpenAI and incur API charges",
    )
    args = parser.parse_args()
    asyncio.run(run(Path("benchmarks/private/luna-baseline.json"), args.live))
