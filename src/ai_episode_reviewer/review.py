"""Stream uploads to a disposable file, then review sampled frames and optional dialogue."""

import asyncio
import os
from hmac import compare_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .media import MAX_BYTES
from .narrative import NarrativeReview, analyze_episode, prepare
from .providers import ProviderError
from .usage import ASTRA, LUNA, TERRA, Usage

router = APIRouter()


class ReviewResult(NarrativeReview):
    model: str
    elapsed_seconds: float
    cost_usd: float


@router.post("/review")
async def analyze(request: Request) -> ReviewResult:
    api = request.app.state.providers
    if not api.settings.configured:
        raise HTTPException(
            503, "Set OPENAI_API_KEY in the backend .env and restart the server."
        )
    code = api.settings.review_access_code
    if not code and (os.getenv("FASTAPICLOUD_DEPLOYMENT_ID") or api.settings.frontend_origin):
        raise HTTPException(503, "A reviewer access code must be configured on the server.")
    if code and not compare_digest(
        request.headers.get("x-review-code", "").encode(),
        code.get_secret_value().encode(),
    ):
        raise HTTPException(401, "Enter the reviewer access code from your invitation.")
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Send a raw video file.")
    lock: asyncio.Lock = request.app.state.review_lock
    if lock.locked():
        raise HTTPException(429, "A review is already running. Try again shortly.")
    async with lock:
        start = perf_counter()
        usage = Usage()
        with TemporaryDirectory(prefix="review-") as folder:
            path = Path(folder) / "upload.mp4"
            with path.open("wb") as file:
                async for chunk in request.stream():
                    if file.tell() + len(chunk) > MAX_BYTES:
                        raise HTTPException(413, "Choose a video up to 256 MiB.")
                    if chunk:
                        await run_in_threadpool(file.write, chunk)
            try:
                episode = await run_in_threadpool(
                    prepare, path, api.settings.transcription_enabled
                )
            except (av.FFmpegError, ValueError, IndexError, ZeroDivisionError) as exc:
                raise HTTPException(
                    422, "Use a playable video up to 10 minutes and 4K resolution."
                ) from exc
        if await request.is_disconnected():
            raise HTTPException(499, "Upload canceled.")
        try:
            review = await analyze_episode(api, episode, usage)
        except (ProviderError, ValidationError, KeyError) as exc:
            raise HTTPException(
                502,
                "OpenAI could not complete the review. Check API access and try again.",
            ) from exc
        if usage.uncertain:
            review.warnings.append(
                "Some requests returned no usage data. The cost estimate excludes those requests."
            )
        return ReviewResult(
            **review.model_dump(),
            model=" + ".join(
                m
                for m in (LUNA, TERRA, ASTRA)
                if any(c.model == m for c in usage.charges)
            ),
            elapsed_seconds=perf_counter() - start,
            cost_usd=float(usage.estimated_usd),
        )
