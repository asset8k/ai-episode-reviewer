import wave
from fractions import Fraction
from io import BytesIO

import av
import cv2
import numpy as np
import pytest

from ai_episode_reviewer import media


def video(path, *, sound=True, frames=20):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.cctx.width, stream.cctx.height = 96, 160
        stream.cctx.pix_fmt = "yuv420p"
        if sound:
            audio = out.add_stream("aac", rate=32000)
            audio.cctx.layout = "mono"
        for i in range(frames):
            pixels = np.full((160, 96, 3), 16 if i < 10 else 224, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = i
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
        if sound:
            samples = np.zeros((1, 64000), dtype=np.float32)
            samples[:, 32000:] = 0.5 * np.sin(
                np.arange(32000) * 2 * np.pi * 440 / 32000
            )
            chunk = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            chunk.sample_rate = 32000
            chunk.time_base = Fraction(1, 32000)
            chunk.pts = 0
            out.mux(audio.encode(chunk))
            out.mux(audio.encode())
    return path


def test_transition_and_audio(tmp_path):
    path = video(tmp_path / "cut.mp4")
    with media.preprocess(path) as m:
        assert (m.width, m.height, m.frame_count, m.fps) == (96, 160, 20, 10)
        assert m.duration_seconds == pytest.approx(2)
        before, after = m.shots
        assert before.start == 0 and before.end == after.start == 1
        assert before.last.timestamp == pytest.approx(0.9)
        assert after.first.timestamp == 1
        assert abs(before.middle.timestamp - 0.5) <= 0.11
        assert before.motion < 0.01 and before.brightness < after.brightness
        assert cv2.imread(str(before.last.path)).mean() < 30
        assert cv2.imread(str(after.first.path)).mean() > 200
        assert m.audio_sample_rate == 32000 and m.audio_channels == 1
        with wave.open(str(m.wav)) as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (
                1,
                16000,
                32000,
            )
        assert len(m.audio_windows) == 8
        assert m.audio_windows[1].rms_dbfs < -70
        assert m.audio_windows[5].rms_dbfs == pytest.approx(-9, abs=1)
        assert m.audio_windows[5].peak_dbfs == pytest.approx(-6, abs=1)
    assert path.exists()
    assert not m.wav.parent.exists()


def test_single_frame_upload_cleanup_on_error(tmp_path):
    stream = BytesIO(video(tmp_path / "single.mp4", sound=False, frames=1).read_bytes())
    with pytest.raises(RuntimeError, match="downstream"), media.preprocess(stream) as m:
        assert m.source.is_file()
        assert m.wav is None and not m.audio_windows
        assert m.shots[0].first == m.shots[0].last
        raise RuntimeError("downstream")
    assert not m.source.parent.exists()
    assert not stream.closed


@pytest.mark.parametrize("payload", [b"", b"invalid file", b"x" * 20])
def test_bad_input_cleanup(payload, monkeypatch, tmp_path):
    monkeypatch.setattr(media, "MAX_BYTES", 16)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(ValueError), media.preprocess(BytesIO(payload)):
        pytest.fail("Invalid media accepted")
    assert not list(tmp_path.iterdir())


def test_baseline_preview_is_silent_and_preserves_time(tmp_path):
    from base64 import b64decode

    from ai_episode_reviewer.baseline import preview

    frames, duration = preview(video(tmp_path / "clip.mp4"))
    assert duration == pytest.approx(2)
    assert [sample.timestamp for sample in frames] == [0, 1]
    for sample in frames:
        assert sample.url.startswith("data:image/jpeg;base64,")
        jpeg = np.frombuffer(b64decode(sample.url.split(",", 1)[1]), dtype=np.uint8)
        assert cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape == (160, 96, 3)


def test_long_baseline_covers_end(tmp_path, monkeypatch):
    from ai_episode_reviewer import baseline

    monkeypatch.setattr(baseline, "MAX_FRAMES", 2)
    frames, duration = baseline.preview(
        video(tmp_path / "long.mp4", sound=False, frames=60)
    )
    assert [f.timestamp for f in frames] == [0, 3]
    assert duration == pytest.approx(6)


def test_review_endpoint(tmp_path, monkeypatch):
    import asyncio
    import json

    import httpx

    from ai_episode_reviewer import review
    from ai_episode_reviewer.app import create_app
    from ai_episode_reviewer.config import Settings

    app = create_app(Settings(_env_file=None, openai_api_key="test"))
    data = video(tmp_path / "episode.mp4").read_bytes()
    headers = {
        "Content-Type": "application/octet-stream",
        "Origin": "http://localhost:3000",
    }
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    requests = []

    def respond(request):
        assert not list(tmp_path.glob("review-*"))
        requests.append(request)
        parts = json.loads(request.content)["input"][0]["content"]
        assert sum(p["type"] == "input_image" for p in parts) == 2
        return httpx.Response(
            200,
            json={
                "usage": {"input_tokens": 1000, "output_tokens": 100},
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "[]"}],
                    }
                ],
            },
        )

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as upstream,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            app.state.providers.http = upstream
            response = await client.post("/review", headers=headers, content=data)
            assert response.status_code == 200
            assert (
                response.headers["access-control-allow-origin"]
                == "http://localhost:3000"
            )
            assert response.json()["cost_usd"] == 0.00015
            assert response.json()["issues"] == []
            assert (
                await client.post("/review", headers=headers, content=b"broken")
            ).status_code == 422
            monkeypatch.setattr(review, "MAX_BYTES", 2)
            assert (
                await client.post("/review", headers=headers, content=data)
            ).status_code == 413
            assert not list(tmp_path.glob("review-*"))
            assert len(requests) == 1

    asyncio.run(run())
