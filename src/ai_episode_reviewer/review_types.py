"""Shared inputs, candidate notes and aligned output for the editorial passes."""

from dataclasses import dataclass, field

from .baseline import Frame
from .dialogue import AudioClip
from .media.detail import Details
from .pacing import Timing
from .schemas import Issue, Review, Transcript


@dataclass
class Episode:
    duration: float
    frames: list[Frame]
    dialogue: list[AudioClip]
    level_changes: list[float]
    cuts: list[float]
    detail: Details = field(default_factory=Details)
    uncertain: list[AudioClip] = field(default_factory=list)
    timing: list[Timing] = field(default_factory=list)


class NarrativeReview(Review):
    priority_indices: list[int]
    evidence_seconds: list[list[float]]
    disputed_indices: list[int]
    transcript_segments: int
    warnings: list[str]

    def chronological(self) -> "NarrativeReview":
        """Apply the same stable sort to every index and evidence list."""
        order = sorted(range(len(self.issues)), key=lambda i: self.issues[i].timestamp)
        priority = set(self.priority_indices)
        disputed = set(self.disputed_indices)
        return self.model_copy(
            update={
                "issues": [self.issues[i] for i in order],
                "evidence_seconds": [self.evidence_seconds[i] for i in order],
                "priority_indices": [j for j, i in enumerate(order) if i in priority],
                "disputed_indices": [j for j, i in enumerate(order) if i in disputed],
            }
        )


@dataclass
class Proposals:
    items: list[tuple[str, Issue]]
    lines: list[Transcript]
    warnings: list[str]
    memory: str
    transcription_complete: bool = True


def distinct_priorities(review: NarrativeReview) -> list[int]:
    """Give one Priority slot to same-category notes covering the same sequence.

    A strict subset of comparison frames adds no new visual evidence. Keep
    the broader comparison and leave the narrower suggestion in All.
    """
    kept = []
    for i in sorted(
        review.priority_indices, key=lambda i: -len(review.evidence_seconds[i])
    ):
        refs = set(review.evidence_seconds[i])
        if len(refs) >= 2 and any(
            review.issues[i].category == review.issues[j].category
            and refs.issubset(review.evidence_seconds[j])
            for j in kept
        ):
            continue
        kept.append(i)
    return sorted(kept)
