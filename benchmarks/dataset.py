"""Read the private evaluation set without exposing it to the inference package."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from ai_episode_reviewer.schemas import Category, Schema

ROOT = Path("microdrama-review-examples")
MANIFEST = Path("benchmarks/private/labels.json")
Split = Literal["dev", "holdout"]


class Note(Schema):
    time: float = Field(ge=0)
    text: str = Field(min_length=1)
    replies: list[str] = Field(default_factory=list)
    category: Category | None = None


class Cut(Schema):
    video: str
    split: Split
    primary: bool
    notes: list[Note]


class Labels(Schema):
    split: Split
    primary: bool
    categories: list[Category]
    notes_sha256: str


def digest(notes: list[dict]) -> str:
    return hashlib.sha256(json.dumps(notes, sort_keys=True).encode()).hexdigest()


def load(root: Path = ROOT, manifest: Path = MANIFEST) -> dict[str, Cut]:
    labels = json.loads(manifest.read_text()) if manifest.exists() else {}
    cuts = {}
    episodes = {}
    for path in sorted(root.glob("*/*/notes.json")):
        data = json.loads(path.read_text())
        episode = path.parent.relative_to(root)
        if episode.parts != (data["series"], data["episode"]):
            raise ValueError(f"Mismatched episode metadata in {path}")
        for version in data["versions"]:
            name = version["video"]
            key = (episode / name).as_posix()
            if name != f"v{version['version']}.mp4" or key in cuts:
                raise ValueError(f"Invalid version in {path}")
            if not (root / key).is_file():
                raise ValueError(f"Missing video {key}")
            rows = version["notes"]
            label = Labels.model_validate(labels[key]) if labels else None
            if label and (
                label.notes_sha256 != digest(rows) or len(label.categories) != len(rows)
            ):
                raise ValueError(f"Stale annotations for {key}")
            notes = [
                Note(
                    time=row["time"],
                    text=row["text"],
                    replies=row.get("replies", []),
                    category=label.categories[i] if label else None,
                )
                for i, row in enumerate(rows)
            ]
            cut = Cut(
                video=key,
                notes=notes,
                split=label.split if label else "dev",
                primary=label.primary if label else bool(notes),
            )
            if cut.primary and not notes:
                raise ValueError(f"Unannotated primary cut {key}")
            if episodes.setdefault(episode, cut.split) != cut.split:
                raise ValueError(f"Cross-split leakage in {episode}")
            cuts[key] = cut
    if not cuts or (labels and set(labels) != set(cuts)):
        raise ValueError("Missing dataset or mismatched label inventory")
    actual = {f.relative_to(root).as_posix() for f in root.glob("*/*/*.mp4")}
    if actual != set(cuts):
        raise ValueError("Found video without matching version metadata")
    return cuts
