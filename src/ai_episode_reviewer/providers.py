"""Explicit, single-attempt calls. No credentials or media in logs."""

import httpx

from .config import Settings
from .schemas import Clip, Transcript
from .usage import ASTRA, LUNA, TERRA, TRANSCRIBE, Usage


class ProviderError(RuntimeError):
    pass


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
            raise ProviderError(f"Provider HTTP {exc.response.status_code}") from None
        except (httpx.RequestError, ValueError):
            raise ProviderError("Provider connection or response failed") from None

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
        result = await self._post("https://api.openai.com/v1/responses", json=payload)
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
        text = "".join(
            part["text"]
            for item in result["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        )
        if result["status"] != "completed" or not text:
            raise ProviderError("Incomplete OpenAI output")
        return text

    async def transcribe(
        self, wav: bytes, clip: Clip, usage: Usage
    ) -> Transcript | None:
        if not self.settings.transcription_enabled:
            return None
        if not 0 < len(wav) <= 25_000_000:
            raise ValueError("Expected a WAV clip of at most 25 MB")
        result = await self._post(
            "https://api.openai.com/v1/audio/transcriptions",
            data={"model": TRANSCRIBE},
            files={"file": ("clip.wav", wav, "audio/wav")},
        )
        usage.audio(clip.end - clip.start)
        return Transcript(**clip.model_dump(), text=result["text"])
