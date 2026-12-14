import asyncio
from types import SimpleNamespace

from benchmarks import baseline


def test_benchmark_split_is_explicit_and_separate(monkeypatch, tmp_path):
    manifest = tmp_path / "labels.json"
    manifest.write_text("{}")
    monkeypatch.setattr(baseline, "MANIFEST", manifest)
    cuts = {
        name: SimpleNamespace(video=name, split=split, primary=primary)
        for name, split, primary in [
            ("a", "dev", True),
            ("b", "holdout", True),
            ("c", "holdout", False),
        ]
    }
    monkeypatch.setattr(baseline, "load", lambda: cuts)
    calls = []
    monkeypatch.setattr(
        baseline, "preview", lambda path: (calls.append(path.name) or [], 1)
    )
    output = tmp_path / "out.json"
    asyncio.run(baseline.run(output, False))
    assert calls == ["a"]
    asyncio.run(baseline.run(output, False, split="holdout"))
    assert calls == ["a", "b"] and not output.exists()
