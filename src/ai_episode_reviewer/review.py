"""Stream uploads to a disposable file, then review sampled frames and optional dialogue."""

import asyncio
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import av
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .media import MAX_BYTES
from .narrative import NarrativeReview, analyze_episode, prepare
from .providers import ProviderError
from .usage import ASTRA, LUNA, TERRA, Usage

router = APIRouter()
PUBLIC_DAILY_REVIEW_LIMIT = 5
PUBLIC_WINDOW_SECONDS = 24 * 60 * 60


class ReviewResult(NarrativeReview):
    model: str
    elapsed_seconds: float
    cost_usd: float


def _validate(request: Request) -> None:
    if not request.app.state.providers.settings.configured:
        raise HTTPException(503, "The review provider is not configured.")
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Send a raw video file.")
    if request.app.state.review_lock.locked():
        raise HTTPException(429, "A review is already running. Try again shortly.")


def _check_budget(state) -> bool:
    hosted = bool(
        os.getenv("FASTAPICLOUD_DEPLOYMENT_ID")
        or state.providers.settings.frontend_origin
    )
    if hosted:
        cutoff = perf_counter() - PUBLIC_WINDOW_SECONDS
        while state.review_starts and state.review_starts[0] <= cutoff:
            state.review_starts.popleft()
        if len(state.review_starts) >= PUBLIC_DAILY_REVIEW_LIMIT:
            raise HTTPException(
                429, "The public demo has reached its review limit. Try again later."
            )
    return hosted


async def _upload(request: Request, path: Path) -> None:
    with path.open("wb") as file:
        async for chunk in request.stream():
            if file.tell() + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Choose a video up to 256 MiB.")
            if chunk:
                await run_in_threadpool(file.write, chunk)


async def _process(
    state, staging: TemporaryDirectory, hosted: bool, start: float
) -> ReviewResult:
    api = state.providers
    usage = Usage()
    try:
        episode = await run_in_threadpool(
            prepare,
            Path(staging.name) / "upload.mp4",
            api.settings.transcription_enabled,
        )
    except (av.FFmpegError, ValueError, IndexError, ZeroDivisionError) as exc:
        raise HTTPException(
            422, "Use a playable video up to 10 minutes and 4K resolution."
        ) from exc
    finally:
        staging.cleanup()
    if hosted:
        state.review_starts.append(perf_counter())
    try:
        review = await analyze_episode(api, episode, usage)
    except (ProviderError, ValidationError, KeyError) as exc:
        raise HTTPException(
            502, "OpenAI could not complete the review. Try again shortly."
        ) from exc
    if usage.uncertain:
        review.warnings.append(
            "Some requests returned no usage data. The cost estimate excludes those requests."
        )
    return ReviewResult(
        **review.model_dump(),
        model=" + ".join(
            m for m in (LUNA, TERRA, ASTRA) if any(c.model == m for c in usage.charges)
        ),
        elapsed_seconds=perf_counter() - start,
        cost_usd=float(usage.estimated_usd),
    )


@router.post("/review")
async def analyze(request: Request) -> ReviewResult:
    _validate(request)
    state = request.app.state
    async with state.review_lock:
        hosted = _check_budget(state)
        start = perf_counter()
        staging = TemporaryDirectory(prefix="review-")
        try:
            await _upload(request, Path(staging.name) / "upload.mp4")
            if await request.is_disconnected():
                raise HTTPException(499, "Upload canceled.")
            return await _process(state, staging, hosted, start)
        finally:
            staging.cleanup()


async def _run_job(
    state, job_id: str, staging: TemporaryDirectory, hosted: bool, start: float
):
    try:
        result = await _process(state, staging, hosted, start)
        state.review_jobs[job_id] = {"status": "complete", "result": result}
    except HTTPException as exc:
        state.review_jobs[job_id] = {"status": "failed", "detail": exc.detail}
    except Exception:
        logging.getLogger("uvicorn.error").exception("Background episode review failed")
        state.review_jobs[job_id] = {
            "status": "failed",
            "detail": "The backend could not complete this review.",
        }
    finally:
        staging.cleanup()
        state.review_lock.release()
        asyncio.get_running_loop().call_later(1800, state.review_jobs.pop, job_id, None)


@router.post("/review/jobs", status_code=202)
async def start_job(request: Request, response: Response):
    _validate(request)
    state = request.app.state
    await state.review_lock.acquire()
    staging = None
    try:
        hosted = _check_budget(state)
        start = perf_counter()
        staging = TemporaryDirectory(prefix="review-")
        await _upload(request, Path(staging.name) / "upload.mp4")
        if await request.is_disconnected():
            raise HTTPException(499, "Upload canceled.")
        job_id = uuid4().hex
        if len(state.review_jobs) >= 32:
            state.review_jobs.pop(next(iter(state.review_jobs)))
        state.review_jobs[job_id] = {"status": "running"}
        task = asyncio.create_task(_run_job(state, job_id, staging, hosted, start))
        state.review_tasks.add(task)
        task.add_done_callback(state.review_tasks.discard)
    except BaseException:
        if staging is not None:
            staging.cleanup()
        state.review_lock.release()
        raise
    response.headers["Cache-Control"] = "no-store"
    return {"job_id": job_id}


@router.get("/review/jobs/{job_id}")
async def read_job(job_id: str, request: Request, response: Response):
    job = request.app.state.review_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Review not found. It may have expired.")
    response.headers["Cache-Control"] = "no-store"
    return job
