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

    # This fixture uses a sine wave. Simulate detected speech for the API test.
    monkeypatch.setattr(
        "ai_episode_reviewer.dialogue.voice_activity",
        lambda pcm: np.ones((len(pcm) + 511) // 512),
    )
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
        if request.url.path.endswith("/transcriptions"):
            assert b"RIFF" in request.content
            return httpx.Response(200, json={"text": "Come back!"})
        body = json.loads(request.content)
        assert body["store"] is False
        output = body["text"]["format"]
        assert output["strict"]
        parts = body["input"][0]["content"]
        prompt = parts[0]["text"]
        has_line = any("Come back!" in part.get("text", "") for part in parts)
        terra = body["model"] == "gpt-6.1-terra"
        if output["schema"]["title"] == "Memory":
            result = {
                "premise": "A departure",
                "characters": [],
                "beats": [],
                "unresolved_questions": [],
            }
        else:
            assert has_line == ("A departure" in prompt)
            result = {"issues": []}
        if terra:
            assert has_line and "story editor" in prompt
            assert body["max_output_tokens"] == 2048
            assert sum(p["type"] == "input_image" for p in parts) == 2
        elif output["schema"]["title"] == "Memory":
            assert sum(p["type"] == "input_image" for p in parts) == 2
            assert not any("cut boundary" in p.get("text", "") for p in parts)
            assert "shot 1.00-2.00s" in parts[3]["text"]
        else:
            assert sum(p["type"] == "input_image" for p in parts) == 4
            assert parts[3]["text"].startswith("Frame 1 at 0.900s · cut boundary")
            assert parts[5]["text"].startswith("Frame 2 at 1.000s · cut boundary")
            assert "shot 0.00-1.00s" in parts[1]["text"]
        return httpx.Response(
            200,
            json={
                "usage": {"input_tokens": 1000, "output_tokens": 100},
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps(result)}
                        ],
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
            assert response.json()["cost_usd"] == 0.00225
            assert "terra" in response.json()["model"]
            assert response.json()["transcript_segments"] == 1
            assert not response.json()["warnings"]
            assert "Come back!" not in response.text
            assert response.json()["issues"] == []
            assert (
                await client.post("/review", headers=headers, content=b"broken")
            ).status_code == 422
            monkeypatch.setattr(review, "MAX_BYTES", 2)
            assert (
                await client.post("/review", headers=headers, content=data)
            ).status_code == 413
            assert not list(tmp_path.glob("review-*"))
            assert len(requests) == 6

    asyncio.run(run())


def test_motion_and_framing():
    from ai_episode_reviewer.media.motion import Motion, flow, similarity
    from ai_episode_reviewer.media.vision import framing

    assert [framing(x) for x in (0, 0.05, 0.2, 0.4)] == [
        "unknown",
        "wide",
        "medium",
        "close",
    ]
    a = np.random.default_rng(3).integers(0, 256, (96, 96), dtype=np.uint8)
    b = np.roll(a, 3, axis=1)
    assert similarity(a, a) == pytest.approx(1, abs=0.001)
    assert similarity(a, b) < 0.2
    assert flow(a, b) < 0.02
    assert flow(a, np.vstack([b[:48], a[48:]])) > 0.02
    assert flow(np.zeros_like(a), b) is None
    motion = Motion()
    for t in (0, 0.25, 0.50, 0.75, 1.0):
        motion.update(t, a)
    motion.update(1.25, b)
    assert motion.longest == 1
    assert motion.still == 0


def test_no_models_and_frame_budget(tmp_path, monkeypatch):
    from ai_episode_reviewer import visual_review, weights
    from ai_episode_reviewer.media.vision import observe

    monkeypatch.setattr(weights, "STORE", tmp_path)
    (tmp_path / "face_detection_yunet_2023mar.onnx").write_bytes(b"corrupted")
    monkeypatch.setattr(visual_review, "MAX_FRAMES", 2)
    with media.preprocess(video(tmp_path / "test.mp4", sound=False)) as clip:
        evidence = observe(clip)
        assert evidence.detectors == ["SSIM", "optical flow"]
        assert all(o.faces is None for o in evidence.shots)
        frames = visual_review.select_frames(clip, evidence)
        assert len(frames) == 2
        assert frames[0].timestamp < 1 <= frames[1].timestamp


def test_face_vectors_are_ephemeral(tmp_path, monkeypatch):
    from ai_episode_reviewer.media import vision

    def face(image, detector, recognizer, obs):
        obs.framing = "medium"
        return np.array([0.6, 0.8])

    monkeypatch.setattr(vision, "load_models", lambda: (object(), object()))
    monkeypatch.setattr(vision, "face_data", face)
    with media.preprocess(video(tmp_path / "test.mp4", sound=False)) as clip:
        evidence = vision.observe(clip)
        a, b = evidence.shots
        assert a.previous_similar_face is None
        assert b.previous_similar_face == a.timestamp
        assert b.repeated_framing == 2
        assert all(
            not isinstance(v, (list, np.ndarray)) for v in b.model_dump().values()
        )
