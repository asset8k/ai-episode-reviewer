import asyncio
import json
import wave
from decimal import Decimal
from io import BytesIO
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.dialogue import AudioClip
from ai_episode_reviewer.listening import listen, select_clips
from ai_episode_reviewer.media.audio import RATE
from ai_episode_reviewer.providers import ProviderError, Providers
from ai_episode_reviewer.schemas import Clip, Transcript
from ai_episode_reviewer.usage import ASTRA, TERRA, Usage


def samples(n=2):
    clips, lines = [], []
    for i in range(n):
        buf = BytesIO()
        with wave.open(buf, "wb") as source:
            source.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            source.writeframes(np.full(RATE * 4, 1000 - i, dtype="<i2").tobytes())
        bounds = Clip(start=i * 4, end=(i + 1) * 4)
        clips.append(AudioClip(bounds, buf.getvalue()))
        lines.append(Transcript(**bounds.model_dump(), text="a word " * (i + 1)))
    return clips, lines


def fake():
    api = AsyncMock(spec=Providers)
    api.settings = Settings(
        _env_file=None,
        openai_api_key="test",
        transcription_enabled=True,
        audio_review_enabled=True,
    )
    return api


def test_clip_sampling_needs_transcribed_speech_and_stays_bounded():
    clips, lines = samples(44)
    lines[-1].text = " "
    selected = select_clips(clips, lines)
    assert clips[-1] not in selected and clips[-2] in selected
    assert sum(c.bounds.end - c.bounds.start for c in selected) <= 104
    assert len(selected) <= 38
    starts = [c.bounds.start for c in selected]
    assert starts == sorted(set(starts))


def test_audio_evidence_and_cost():
    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == ASTRA and body["store"] is False
        assert body["max_output_tokens"] <= 600
        audio = [
            part
            for part in body["input"][0]["content"]
            if part["type"] == "input_audio"
        ]
        assert len(audio) == 2 and all(
            p["audio_url"].startswith("data:audio/wav;base64,") for p in audio
        )
        result = json.dumps(
            {
                "issues": [
                    {"clip": i, "offset": 0, "note": "Check emphasis."}
                    for i in (2, 2, 0, 9)
                ]
            }
        )
        return httpx.Response(
            200,
            json={
                "usage": {
                    "input_tokens": 300,
                    "output_tokens": 100,
                    "input_tokens_details": {"audio_tokens": 80},
                },
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": result}],
                    }
                ],
                "status": "completed",
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            usage = Usage()
            notes, warning = await listen(
                Providers(fake().settings, client), *samples(), usage
            )
            assert warning is None and len(notes) == 1
            assert notes[0].timestamp == 4 and notes[0].category == "audio"
            assert usage.estimated_usd == Decimal("0.00704")

    asyncio.run(run())


@pytest.mark.parametrize("flag", ["transcription_enabled", "audio_review_enabled"])
def test_opt_out_and_budget(flag):
    api = fake()
    setattr(api.settings, flag, False)
    assert asyncio.run(listen(api, *samples(), Usage())) == ([], None)
    setattr(api.settings, flag, True)
    usage = Usage()
    usage.tokens(TERRA, 179000, 0)
    notes, warning = asyncio.run(listen(api, *samples(), usage))
    assert not notes and "budget" in warning
    api.openai.assert_not_awaited()


def test_listening_failure_no_retries():
    api = fake()
    api.openai.side_effect = ProviderError("private")
    notes, warning = asyncio.run(listen(api, *samples(), Usage()))
    assert not notes and "unavailable" in warning and "private" not in warning
    api.openai.assert_awaited_once()


def test_listening_defaults_on_with_audio(monkeypatch):
    monkeypatch.delenv("AUDIO_REVIEW_ENABLED", raising=False)
    api = fake()
    api.settings = Settings(_env_file=None, transcription_enabled=True)
    assert api.settings.audio_review_enabled


def test_phrase_offset_has_preroll_and_falls_back_to_the_clip_start():
    api = fake()
    api.openai.return_value = json.dumps(
        {
            "issues": [
                {"clip": 1, "offset": 2.0, "note": "Hold the stressed syllable."},
                {"clip": 2, "offset": 4.0, "note": "Separate the last words."},
            ]
        }
    )
    notes, warning = asyncio.run(listen(api, *samples(), Usage()))
    assert warning is None
    assert [n.timestamp for n in notes] == pytest.approx([1.78, 4])
