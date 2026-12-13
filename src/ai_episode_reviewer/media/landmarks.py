"""Isolated CPU-only MediaPipe worker. Read temporary frames and report motion only."""

import json
import sys


def main():
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    job = json.load(sys.stdin)
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=job["model"],
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        output_face_blendshapes=True,
        num_faces=2,
    )
    results = []
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for paths in job["shots"]:
            observations = []
            for path in paths:
                detection = detector.detect(mp.Image.create_from_file(path))
                if len(detection.face_blendshapes) != 1:
                    continue
                scores = {
                    c.category_name: c.score for c in detection.face_blendshapes[0]
                }
                observations.append(
                    [
                        scores["browInnerUp"],
                        (scores["browDownLeft"] + scores["browDownRight"]) / 2,
                        (scores["mouthSmileLeft"] + scores["mouthSmileRight"]) / 2,
                        scores["jawOpen"],
                    ]
                )
            if len(observations) < 2:
                results.append(None)
                continue
            # Report only motion magnitudes, without assigning any emotion.
            results.append(
                [round(max(v) - min(v), 2) for v in zip(*observations, strict=True)]
            )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
