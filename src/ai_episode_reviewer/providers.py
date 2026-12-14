"""Explicit, single-attempt calls. No credentials or media in logs."""

import asyncio

import httpx
from pydantic import ValidationError

from .config import Settings
from .schemas import Clip, Transcript
from .usage import (
    ASTRA,
    LUNA,
    TERRA,
    TRANSCRIBE,
    BudgetExceeded,
    Usage,
    estimate_request,
    transcription_cost,
)


class ProviderError(RuntimeError):
    pass


class UnconfirmedRequest(ProviderError):
    """A request may have been processed despite a missing response."""


class Providers:
    def __init__(self, settings: Settings, http: httpx.AsyncClient):
        self.settings = settings
        self.http = http

    async def _post(self, url: str, **kwargs) -> dict:
        key = self.settings.openai_api_key
        if not key:
            raise ProviderError("Missing provider key")
        try:
            response = await self.http.post(
                url,
                headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                **kwargs,
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            kind = UnconfirmedRequest if status >= 500 else ProviderError
            raise kind(f"Provider HTTP {status}") from None
        except (httpx.RequestError, ValueError):
            raise UnconfirmedRequest("Provider connection or response failed") from None

    async def openai(
        self,
        model: str,
        content: list[dict],
        usage: Usage,
        *,
        schema: dict | None = None,
        max_tokens: int = 4096,
        estimated_audio_tokens: int = 0,
    ) -> str:
        if model not in (LUNA, TERRA, ASTRA):
            raise ValueError("Unsupported review model")
        payload = {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "store": False,
            "max_output_tokens": max_tokens,
        }
        if schema is not None:
            payload["reasoning"] = {"effort": "low"}
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "episode",
                    "strict": True,
                    "schema": schema,
                }
            }
        cost = estimate_request(
            model,
            content,
            max_tokens,
            schema=schema,
            audio_tokens=estimated_audio_tokens,
        )
        try:
            with usage.reserve(cost):
                result = await self._post(
                    "https://api.openai.com/v1/responses", json=payload
                )
                counts = result["usage"]
                inputs = counts["input_tokens"]
                detail = counts.get("input_tokens_details") or {}
                usage.tokens(
                    model,
                    inputs,
                    counts["output_tokens"],
                    audio_tokens=detail.get("audio_tokens")
                    or min(inputs, estimated_audio_tokens),
                )
        except BudgetExceeded as exc:
            raise ProviderError(str(exc)) from exc
        except asyncio.CancelledError:
            usage.uncertain += cost
            raise
        except (
            KeyError,
            UnconfirmedRequest,
            ValueError,
            TypeError,
            AttributeError,
        ) as exc:
            usage.uncertain += cost
            raise ProviderError("OpenAI usage unavailable") from exc
        try:
            text = "".join(
                part["text"]
                for item in result["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError("Invalid OpenAI output") from exc
        if result.get("status") != "completed" or not text:
            raise ProviderError("Incomplete OpenAI output")
        return text

    async def transcribe(
        self, wav: bytes, clip: Clip, usage: Usage
    ) -> Transcript | None:
        if not self.settings.transcription_enabled:
            return None
        if not 0 < len(wav) <= 25_000_000:
            raise ValueError("Expected a WAV clip of at most 25 MB")
        duration = clip.end - clip.start
        cost = transcription_cost(duration)
        try:
            with usage.reserve(cost):
                result = await self._post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    data={"model": TRANSCRIBE},
                    files={"file": ("clip.wav", wav, "audio/wav")},
                )
                usage.audio(duration)
        except BudgetExceeded as exc:
            raise ProviderError(str(exc)) from exc
        except (UnconfirmedRequest, asyncio.CancelledError):
            usage.uncertain += cost
            raise
        try:
            return Transcript(**clip.model_dump(), text=result["text"])
        except (KeyError, TypeError, ValidationError) as exc:
            raise ProviderError("Invalid transcription output") from exc
