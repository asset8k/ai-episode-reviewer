"""Exercise per-episode accounting at the HTTP boundary, without external calls."""

import asyncio
from contextlib import asynccontextmanager
from decimal import Decimal

import httpx
import pytest

from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.providers import ProviderError, Providers
from ai_episode_reviewer.schemas import Clip
from ai_episode_reviewer.usage import (
    ASTRA,
    HEADROOM,
    TARGET_USD,
    TERRA,
    BudgetExceeded,
    Usage,
    estimate_request,
    token_cost,
    transcription_cost,
)

PARTS = [{"type": "input_text", "text": "Review the scene."}]
LIMIT = 512
CLIP = Clip(start=2.5, end=5)
SPENDABLE = TARGET_USD - HEADROOM
COUNTS = {"input_tokens": 101, "output_tokens": 32}
ACTUAL = token_cost(TERRA, 101, 32)
OUTPUT = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]


@asynccontextmanager
async def mocked(handler):
    settings = Settings(
        _env_file=None, openai_api_key="mock", transcription_enabled=True
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        yield Providers(settings, http)


def reservation(audio):
    if audio:
        return transcription_cost(CLIP.end - CLIP.start)
    return estimate_request(TERRA, PARTS, LIMIT)


async def request(api, usage, audio=False):
    if audio:
        return await api.transcribe(b"synthetic", CLIP, usage)
    return await api.openai(TERRA, PARTS, usage, max_tokens=LIMIT)


def test_concurrent_requests_cannot_both_spend_the_last_reservation():
    async def run():
        usage = Usage()
        started, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def handler(req):
            calls.append(req.url.path)
            assert len(calls) == 1, "A blocked request reached the transport"
            started.set()
            await finish.wait()
            return httpx.Response(
                200, json={"status": "completed", "usage": COUNTS, "output": OUTPUT}
            )

        async with mocked(handler) as api:
            # One review has just enough remaining for one maximum-length answer.
            with usage.reserve(SPENDABLE - reservation(False)):
                task = asyncio.create_task(request(api, usage))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    assert usage.pending == SPENDABLE and usage.remaining_usd == 0
                    assert usage.estimated_usd == 0
                    for audio in (False, True):
                        with pytest.raises(ProviderError, match="cost limit"):
                            await request(api, usage, audio)
                    assert len(calls) == 1
                finally:
                    finish.set()
                assert await task == "done"
                assert usage.remaining_usd == reservation(False) - ACTUAL
            assert usage.estimated_usd == ACTUAL
            assert usage.pending == usage.uncertain == 0
            assert usage.remaining_usd == SPENDABLE - ACTUAL

    asyncio.run(run())


@pytest.mark.parametrize("audio", [False, True], ids=["responses", "transcription"])
@pytest.mark.parametrize(
    "failure", ["timeout", "server", "malformed_json", "cancelled"]
)
def test_unconfirmed_request_cannot_be_spent_again(audio, failure):
    async def run():
        usage = Usage()
        cost = reservation(audio)
        calls = []

        async def handler(req):
            calls.append(req.url.path)
            assert usage.pending == SPENDABLE
            if failure == "timeout":
                raise httpx.ReadTimeout("private", request=req)
            if failure == "cancelled":
                raise asyncio.CancelledError()
            if failure == "server":
                return httpx.Response(503, text="private")
            return httpx.Response(200, content=b'{"usage":')

        async with mocked(handler) as api, asyncio.timeout(2):
            with usage.reserve(SPENDABLE - cost):
                kind = (
                    asyncio.CancelledError if failure == "cancelled" else ProviderError
                )
                with pytest.raises(kind) as exc:
                    await request(api, usage, audio)
                assert "private" not in str(exc.value)
                assert usage.uncertain == cost and usage.estimated_usd == 0
                assert usage.remaining_usd == 0
                with pytest.raises(ProviderError, match="cost limit"):
                    await request(api, usage, audio)
                assert len(calls) == 1
            assert usage.pending == 0 and usage.remaining_usd == SPENDABLE - cost

    asyncio.run(run())


@pytest.mark.parametrize("audio", [False, True], ids=["responses", "transcription"])
def test_rejection_releases_reservation_without_charging_or_retrying(audio):
    async def run():
        usage = Usage()
        calls = []

        def handler(req):
            calls.append(req.url.path)
            assert usage.pending == reservation(audio)
            return httpx.Response(429, text="private")

        async with mocked(handler) as api:
            with pytest.raises(ProviderError, match="^Provider HTTP 429$"):
                await request(api, usage, audio)
        assert len(calls) == 1
        assert usage.estimated_usd == usage.uncertain == usage.pending == 0
        assert usage.remaining_usd == SPENDABLE

    asyncio.run(run())


@pytest.mark.parametrize(
    "counts",
    [
        None,
        {},
        {**COUNTS, "output_tokens": -1},
        {**COUNTS, "input_tokens_details": ["unexpected"]},
    ],
)
def test_invalid_usage_keeps_estimate_without_misreporting_measured_charges(counts):
    async def run():
        usage = Usage()
        data = {"status": "completed", "usage": counts, "output": OUTPUT}
        async with mocked(lambda _: httpx.Response(200, json=data)) as api:
            with pytest.raises(ProviderError):
                await request(api, usage)
        assert usage.pending == usage.estimated_usd == 0
        assert usage.uncertain == reservation(False)
        assert usage.remaining_usd == SPENDABLE - usage.uncertain

    asyncio.run(run())


@pytest.mark.parametrize(
    "response",
    [
        {"status": "incomplete", "output": OUTPUT},
        {"status": "completed", "output": []},
        {"status": "completed", "output": None},
        {"status": "completed"},
        {"status": "completed", "output": [{"type": "message", "content": None}]},
    ],
)
def test_invalid_output_preserves_known_usage_exactly_once(response):
    async def run():
        usage = Usage()
        data = {**response, "usage": COUNTS}
        async with mocked(lambda _: httpx.Response(200, json=data)) as api:
            with pytest.raises(ProviderError):
                await request(api, usage)
        assert usage.pending == usage.uncertain == 0
        assert usage.estimated_usd == ACTUAL and len(usage.charges) == 1
        assert usage.remaining_usd == SPENDABLE - ACTUAL

    asyncio.run(run())


def test_missing_transcript_still_counts_uploaded_duration():
    async def run():
        usage = Usage()
        async with mocked(lambda _: httpx.Response(200, json={})) as api:
            with pytest.raises(ProviderError):
                await request(api, usage, audio=True)
        assert usage.pending == usage.uncertain == 0
        assert usage.estimated_usd == reservation(True) and len(usage.charges) == 1

    asyncio.run(run())


def test_negative_reservation_and_unknown_media_cannot_create_credit():
    usage = Usage()
    with pytest.raises(BudgetExceeded), usage.reserve(Decimal("-0.01")):
        pytest.fail("Accepted a negative reservation")
    assert usage.pending == 0 and usage.remaining_usd == SPENDABLE
    for kind in ("input_audio", "unknown"):
        with pytest.raises(ValueError):
            estimate_request(ASTRA, [{"type": kind}], LIMIT)


def test_higher_than_reserved_usage_stops_further_calls_without_hiding_cost():
    """Unexpected input usage may consume headroom, but cannot fund more work."""

    async def run():
        usage = Usage()
        # Leave exactly the estimate for one response request.
        usage.tokens(TERRA, int((SPENDABLE - reservation(False)) * 1_000_000), 0)
        assert usage.remaining_usd == reservation(False)
        calls = []

        def handler(req):
            calls.append(req.url.path)
            return httpx.Response(
                200,
                json={
                    "usage": {"input_tokens": 1500, "output_tokens": LIMIT},
                    "status": "completed",
                    "output": OUTPUT,
                },
            )

        async with mocked(handler) as api:
            assert await request(api, usage) == "done"
            assert SPENDABLE < usage.estimated_usd <= TARGET_USD
            assert usage.remaining_usd == 0 and usage.pending == 0
            with pytest.raises(ProviderError, match="cost limit"):
                await request(api, usage, audio=True)
            assert len(calls) == 1

    asyncio.run(run())
