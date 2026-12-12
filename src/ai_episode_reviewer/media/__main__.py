import argparse
import json
from pathlib import Path
from time import perf_counter

from . import preprocess
from .vision import observe


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a video offline without storing frames or audio"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    try:
        with preprocess(args.video) as media:
            evidence = observe(media)
            result = media.model_dump(
                exclude={"shots", "audio_windows", "source", "wav"}
            )
            result.update(
                detectors=evidence.detectors,
                shots_with_faces=sum(bool(obs.faces) for obs in evidence.shots),
                shot_count=len(media.shots),
                audio_window_count=len(media.audio_windows),
                elapsed_seconds=round(perf_counter() - start, 3),
            )
            if args.details:
                result["observations"] = [obs.model_dump() for obs in evidence.shots]
                result["shots"] = [
                    s.model_dump(
                        exclude={k: {"path"} for k in ("first", "middle", "last")}
                    )
                    for s in media.shots
                ]
                result["audio_windows"] = [w.model_dump() for w in media.audio_windows]
            print(json.dumps(result, indent=2))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
