"""Time the local visual pipeline on development cuts only, without API calls."""

import json
import resource
import sys
from time import perf_counter, process_time

from ai_episode_reviewer.media import preprocess
from ai_episode_reviewer.media.vision import observe
from ai_episode_reviewer.visual_review import select_frames

from .dataset import MANIFEST, ROOT, load


def measure(path):
    start = perf_counter()
    cpu = process_time()
    with preprocess(path) as media:
        decoded = perf_counter()
        evidence = observe(media)
        analyzed = perf_counter()
        frames = select_frames(media, evidence)
        shots = evidence.shots
    return {
        "video": str(path.relative_to(ROOT)),
        "detectors": evidence.detectors,
        "shots": len(shots),
        "shots_with_faces": sum(bool(s.faces) for s in shots),
        "face_pairs": sum(s.previous_similar_face is not None for s in shots),
        "repeated_views": sum(s.previous_similar_view is not None for s in shots),
        "still_shots": sum(s.still_seconds >= 1 for s in media.shots),
        "frames": len(frames),
        "preprocess_s": round(decoded - start, 2),
        "vision_s": round(analyzed - decoded, 2),
        "total_s": round(perf_counter() - start, 2),
        "cpu_s": round(process_time() - cpu, 2),
        "process_peak_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            1,
        ),
    }


if __name__ == "__main__":
    if not MANIFEST.exists():
        raise ValueError("Provide the private split manifest first")
    for cut in load().values():
        if cut.primary and cut.split == "dev":
            print(json.dumps(measure(ROOT / cut.video)), flush=True)
