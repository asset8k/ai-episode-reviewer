import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from ai_episode_reviewer.app import create_app
from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.providers import ProviderError, Providers
from ai_episode_reviewer.schemas import Clip, Review
from ai_episode_reviewer.usage import LUNA, TERRA, Usage


def config(**kwargs):
    return Settings(
        _env_file=None,
        openai_api_key="oa-test",
        transcription_enabled=kwargs.get("audio", True),
    )


def test_health(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def check(settings, expected):
        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            response = await client.get("/health")
            assert response.status_code == 200
            assert response.json()["providers_configured"] is expected
            assert "oa-test" not in response.text

    asyncio.run(check(Settings(_env_file=None), False))
    asyncio.run(check(config(), True))


@pytest.mark.parametrize("timestamp", [-1, 10, float("nan")])
def test_invalid_timestamps(timestamp):
    with pytest.raises(ValidationError):
        Review(
            duration_seconds=10,
            issues=[
                {
                    "timestamp": timestamp,
                    "category": "story",
                    "severity": "minor",
                    "description": "Long pause.",
                }
            ],
        )


def test_providers_and_cost():
    def respond(request):
        key = request.headers["authorization"]
        assert request.url.host == "api.openai.com" and key == "Bearer oa-test"
        if request.url.path == "/v1/audio/transcriptions":
            assert b"gpt-transcribe" in request.content
            return httpx.Response(200, json={"text": "hello"})
        assert request.url.path == "/v1/responses"
        assert json.loads(request.content)["store"] is False
        return httpx.Response(
            200,
            json={
                "usage": {"input_tokens": 1000, "output_tokens": 100},
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "checked"}],
                    }
                ],
                "status": "completed",
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            api = Providers(config(), http)
            usage = Usage()
            transcript = await api.transcribe(b"sample", Clip(start=5, end=125), usage)
            assert (transcript.start, transcript.end, transcript.text) == (
                5,
                125,
                "hello",
            )
            assert usage.estimated_usd == Decimal("0.009")
            for model in (LUNA, TERRA):
                assert (
                    await api.openai(
                        model, [{"type": "input_text", "text": "check"}], usage
                    )
                    == "checked"
                )
            assert usage.estimated_usd == Decimal("0.01065")
            assert Usage().estimated_usd == 0

    asyncio.run(run())


def test_opt_out_and_no_retry():
    requests = []

    def fail(request):
        requests.append(request)
        return httpx.Response(429, text="sensitive details")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http:
            api = Providers(config(audio=False), http)
            usage = Usage()
            assert await api.transcribe(b"clip", Clip(start=0, end=1), usage) is None
            assert not requests
            with pytest.raises(ProviderError, match="^Provider HTTP 429$"):
                await api.openai(LUNA, [], usage)
            assert len(requests) == 1
            assert usage.estimated_usd == 0

    asyncio.run(run())


def test_baseline_review():
    from ai_episode_reviewer.baseline import Frame, review_preview

    def respond(request):
        assert request.url.host == "api.openai.com"
        body = json.loads(request.content)
        assert body["model"] == LUNA
        parts = body["input"][0]["content"]
        assert parts[1] == {"type": "input_text", "text": "2.200s"}
        assert parts[2]["type"] == "input_image"
        assert parts[2]["detail"] == "low"
        finding = {
            "timestamp": 2.2,
            "category": "story",
            "description": "The opening drags.",
            "severity": "minor",
        }
        return httpx.Response(
            200,
            json={
                "usage": {"input_tokens": 120, "output_tokens": 30},
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps([finding])}
                        ],
                    }
                ],
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            usage = Usage()
            review = await review_preview(
                Providers(config(), http),
                [Frame(2.2, "data:image/jpeg;base64,AA==")],
                10,
                usage,
            )
            assert review.issues[0].timestamp == 2.2
            assert len(usage.charges) == 1

    asyncio.run(run())


def test_two_minute_budget_scenario():
    usage = Usage()
    usage.tokens(LUNA, 125000, 4096)
    usage.tokens(TERRA, 35000, 4096)
    usage.audio(120)
    assert usage.estimated_usd == Decimal("0.079028")


def test_hosted_review_accepts_no_code_and_limits_paid_starts():
    from time import perf_counter

    from ai_episode_reviewer.review import PUBLIC_DAILY_REVIEW_LIMIT

    async def check():
        cfg = config()
        cfg.frontend_origin = "https://review.example.com"
        app = create_app(cfg)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            headers = {"Content-Type": "application/octet-stream"}
            response = await client.post("/review", content=b"invalid", headers=headers)
            assert response.status_code == 422
            assert not app.state.review_starts
            app.state.review_starts.extend([perf_counter()] * PUBLIC_DAILY_REVIEW_LIMIT)
            response = await client.post("/review", content=b"invalid", headers=headers)
            assert response.status_code == 429

    asyncio.run(check())


def test_background_review_returns_before_analysis(monkeypatch):
    from ai_episode_reviewer import review as route

    async def check():
        release = asyncio.Event()

        async def process(state, staging, hosted, start):
            assert (route.Path(staging.name) / "upload.mp4").read_bytes() == b"test"
            await release.wait()
            return {"issues": [{"timestamp": 1.5}]}

        monkeypatch.setattr(route, "_process", process)
        app = create_app(config())
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            response = await client.post(
                "/review/jobs",
                content=b"test",
                headers={"Content-Type": "application/octet-stream"},
            )
            assert response.status_code == 202
            job_url = "/review/jobs/" + response.json()["job_id"]
            assert (await client.get(job_url)).json() == {"status": "running"}
            release.set()
            await asyncio.gather(*tuple(app.state.review_tasks))
            assert (await client.get(job_url)).json() == {
                "status": "complete",
                "result": {"issues": [{"timestamp": 1.5}]},
            }
            assert not app.state.review_lock.locked()

    asyncio.run(check())
