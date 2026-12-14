import asyncio
import base64
import itertools
import json
import wave
from dataclasses import replace
from decimal import Decimal
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from ai_episode_reviewer import dialogue
from ai_episode_reviewer.config import Settings
from ai_episode_reviewer.dialogue import AudioClip
from ai_episode_reviewer.listening import (
    LISTENING_USD,
    MAX_EXCERPT,
    MAX_WITH_CONTEXT,
    AudioNote,
    listen,
    listening_excerpts,
    phrase_time,
    select_clips,
)
from ai_episode_reviewer.media.audio import RATE
from ai_episode_reviewer.media.models import AudioWindow
from ai_episode_reviewer.providers import ProviderError, Providers
from ai_episode_reviewer.schemas import Clip, Transcript
from ai_episode_reviewer.usage import ASTRA, TERRA, Usage, estimate_request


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
    usage.tokens(TERRA, 199000, 0)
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


def test_phrase_offset_is_precise_and_falls_back_to_the_clip_start():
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
    assert [n.timestamp for n in notes] == pytest.approx([2, 4])


def test_distinct_issues_on_one_phrase_survive_but_duplicates_do_not():
    api = fake()
    api.openai.return_value = json.dumps(
        {
            "issues": [
                {"clip": 2, "offset": 1, "note": "Bring the voice forward."},
                {"clip": 1, "offset": 1, "note": "Lift the final syllable."},
                {"clip": 1, "offset": 1, "note": "Pause before the answer."},
                {"clip": 1, "offset": 1, "note": "LIFT the final syllable!"},
            ]
        }
    )
    notes, warning = asyncio.run(listen(api, *samples(), Usage()))
    assert warning is None
    assert [(n.timestamp, n.description) for n in notes] == [
        (1, "Lift the final syllable."),
        (1, "Pause before the answer."),
        (5, "Bring the voice forward."),
    ]


def test_unique_quoted_phrase_corrects_only_large_offset_errors():
    lines = [
        Transcript(start=15, end=17, text="Do you remember?"),
        Transcript(start=18, end=21, text="What was his name?"),
    ]
    bounds = Clip(start=14, end=22)
    note = AudioNote(clip=1, offset=1.0, note="Pause before “his name”.")
    assert phrase_time(note, bounds, lines) == 19.5
    # An accurate anchor remains more precise than the transcript interval.
    note.offset = 6.25
    assert phrase_time(note, bounds, lines) == 20.25
    lines[0].text = "His name, do you remember?"
    note.offset = 1.0
    assert phrase_time(note, bounds, lines) == 15


def test_original_audio_restores_weak_onsets_and_bridges_short_asr_gaps(
    tmp_path, monkeypatch
):
    # Use a unique sequence of samples so duplication, compression and
    # replacing pauses by silence would all be visible in the assertion.
    pcm = np.arange(8 * RATE, dtype="<i2")
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())
    windows = [
        AudioWindow(start=i / 4, end=(i + 1) / 4, rms_dbfs=-20, peak_dbfs=-5)
        for i in range(32)
    ]
    media = SimpleNamespace(wav=path, shots=[], audio_windows=windows)
    scores = np.zeros(250)
    scores[65:100] = 1
    scores[135:220] = 1
    monkeypatch.setattr(dialogue, "voice_activity", lambda pcm: scores)
    clips = dialogue.split_audio(media, analyze_speech=True)
    assert len(clips) == 2 and clips[0].bounds.start > 1.5
    assert clips[0].bounds.end < clips[1].bounds.start
    assert clips[0].source_pcm is clips[1].source_pcm
    assert "source_pcm" not in repr(clips[0])
    lines = [Transcript(**c.bounds.model_dump(), text="Some dialogue") for c in clips]
    api = fake()
    api.openai.return_value = (
        '{"issues":[{"clip":1,"offset":0.5,"note":"Raise the address."}]}'
    )
    notes, warning = asyncio.run(listen(api, clips, lines, Usage()))
    assert warning is None and notes[0].timestamp == 0.5
    parts = api.openai.await_args.args[1]
    (audio,) = [p for p in parts if p["type"] == "input_audio"]
    raw = base64.b64decode(audio["audio_url"].partition(",")[2])
    with wave.open(BytesIO(raw)) as wav:
        assert wav.readframes(wav.getnframes()) == pcm.tobytes()


def test_long_cut_keeps_chronological_excerpts_and_one_price_reservation():
    clips, lines = samples(42)
    raw = bytes(RATE * 2 * 260)
    for i, c in enumerate(clips):
        bounds = Clip(start=6 * i + 1, end=6 * i + 5)
        clips[i] = replace(c, bounds=bounds, source_pcm=raw)
        lines[i] = Transcript(**bounds.model_dump(), text=lines[i].text)
    chosen = select_clips(clips, lines)
    excerpts = listening_excerpts(chosen)
    assert all(a.bounds.end <= b.bounds.start for a, b in itertools.pairwise(excerpts))
    assert excerpts[-1].bounds.end > lines[-1].end
    assert sum(c.bounds.end - c.bounds.start for c in excerpts) <= MAX_WITH_CONTEXT
    assert max(c.bounds.end - c.bounds.start for c in excerpts) <= MAX_EXCERPT
    assert all(
        any(
            r.bounds.start <= c.bounds.start and c.bounds.end <= r.bounds.end
            for r in excerpts
        )
        for c in chosen
    )
    api = fake()
    api.openai.return_value = '{"issues":[]}'
    usage = Usage()
    assert asyncio.run(listen(api, clips, lines, usage)) == ([], None)
    api.openai.assert_awaited_once()
    model, parts, _ = api.openai.await_args.args
    kw = api.openai.await_args.kwargs
    ceiling = estimate_request(
        model,
        parts,
        kw["max_tokens"],
        schema=kw["schema"],
        audio_tokens=kw["estimated_audio_tokens"],
    )
    assert ceiling <= LISTENING_USD
    # Do not spend a reservation already held by another concurrent pass.
    with usage.reserve(Decimal("0.19")):
        skipped, warning = asyncio.run(listen(api, clips, lines, usage))
    assert not skipped and "budget" in warning
    api.openai.assert_awaited_once()
