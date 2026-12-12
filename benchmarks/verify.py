"""Isolate verification using frozen, private development predictions."""

import argparse
import asyncio
import json
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import httpx

from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.narrative import prepare
from ai_episode_reviewer.providers import Providers
from ai_episode_reviewer.schemas import Review
from ai_episode_reviewer.usage import Usage
from ai_episode_reviewer.verification import verify

from .dataset import MANIFEST, ROOT, load
from .scoring import Run

PRIVATE = Path("benchmarks/private")


def inputs() -> list[Run]:
    if not MANIFEST.is_file():
        raise ValueError("Private split manifest required")
    videos = {c.video for c in load().values() if c.primary and c.split == "dev"}
    rows = [
        Run.model_validate(row)
        for row in json.loads((PRIVATE / "specialists.json").read_text())
    ]
    if len(rows) != len(videos) or {r.video for r in rows} != videos:
        raise ValueError("Expected the frozen primary development cuts only")
    return rows


async def run(live: bool):
    rows = inputs()
    output = PRIVATE / "verified.json"
    done = []
    if live and output.exists():
        done = json.loads(output.read_text())
        if [Run.model_validate(r).video for r in done] != [
            r.video for r in rows[: len(done)]
        ]:
            raise ValueError("Incompatible verification checkpoint")
    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10)) as http:
        api = Providers(Settings(), http)
        for row in rows[len(done) :]:
            episode = prepare(ROOT / row.video, False)
            times = {frame.timestamp for frame in episode.frames}
            if episode.duration != row.review.duration_seconds or any(
                i.timestamp not in times for i in row.review.issues
            ):
                raise ValueError("Saved predictions do not match the sampled timeline")
            print(row.video, len(row.review.issues), "candidates", flush=True)
            if not live:
                continue
            usage = Usage()
            start = perf_counter()
            result = await verify(
                api,
                episode.frames,
                row.review.issues,
                usage,
                prior_usd=Decimal(str(row.cost_usd)),
                shortlist=row.priority_indices,
            )
            elapsed = perf_counter() - start
            print(
                len(result.issues),
                "kept",
                len(result.priority_indices),
                "priority",
                len(result.unchecked_indices),
                "unchecked",
                round(elapsed, 2),
                "seconds",
                usage.estimated_usd,
                "USD",
                flush=True,
            )
            if (
                result.issues
                and len(result.unchecked_indices) == len(result.issues)
                and len(result.issues) == len(row.review.issues)
            ):
                raise ValueError(
                    "No checks completed. Check provider access and budget."
                )
            verified = Run(
                video=row.video,
                review=Review(duration_seconds=episode.duration, issues=result.issues),
                priority_indices=result.priority_indices,
                evidence_seconds=result.evidence_seconds,
                disputed_indices=result.disputed_indices,
                cost_usd=row.cost_usd + float(usage.estimated_usd),
                elapsed_seconds=row.elapsed_seconds + elapsed,
            )
            done.append(verified.model_dump())
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(done, indent=2))
            tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send sampled development frames and saved predictions to OpenAI",
    )
    asyncio.run(run(parser.parse_args().live))
