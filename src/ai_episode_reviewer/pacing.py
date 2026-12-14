"""Check timing claims against the source clock, without another provider call."""

import itertools
import re
from dataclasses import dataclass

from .schemas import Transcript


@dataclass(frozen=True)
class Timing:
    start: float
    end: float
    motion: float
    brightness: float
    faces: int | None = None
    peak_speed: float = 0
    similar_to_previous: bool = False

    @property
    def seconds(self) -> float:
        return self.end - self.start


_NUMBER = r"\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten"
_DURATION = re.compile(rf"\b({_NUMBER})[- ]seconds?\b", re.IGNORECASE)
_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
]


def credible_duration(
    text: str, shot: Timing, *, neighbor: Timing | None = None
) -> bool:
    """Validate explicit descriptions of this shot. Allow rounding and edit proposals."""
    duration = shot.seconds
    if neighbor and re.search(
        r"\b(?:across|over|for) (?:both|the two)\b", text, re.IGNORECASE
    ):
        if min(abs(shot.end - neighbor.start), abs(neighbor.end - shot.start)) > 0.001:
            return False
        duration += neighbor.seconds
    if (
        re.search(r"\b(?:sub-second|under a second)\b", text, re.IGNORECASE)
        and duration >= 1.05
    ):
        return False
    match = _DURATION.search(text)
    if not match or re.search(
        r"\b(?:by|to|another|about|add|hold for) $",
        text[: match.start()],
        re.IGNORECASE,
    ):
        return True
    raw = match[1].lower()
    seconds = _WORDS.index(raw) if raw in _WORDS else float(raw)
    tolerance = 0.55 if "." not in raw else 0.1
    return abs(seconds - duration) <= tolerance


def slow_holds(timing: list[Timing], lines: list[Transcript]) -> list[int]:
    """Nominate one sustained low-motion hold per dialogue break, up to three.

    Require speech on both sides. Silence, title cards and sparse transcripts
    can otherwise generate many speculative notes. Motion is mean frame change
    on a 0-1 luminance scale. This is an editing suggestion, never a defect.
    """
    if len(lines) < 2:
        return []
    choices = []
    for before, after in itertools.pairwise(lines):
        gap = after.start - before.end
        if not 6 <= gap <= 30:
            continue
        candidates = [
            i
            for i, t in enumerate(timing)
            if t.start >= before.end
            and t.end <= after.start
            and t.seconds >= 3 - 1e-6
            and t.motion < 0.01
            and 0.04 < t.brightness < 0.96
        ]
        if candidates:
            choices.append(max(candidates, key=lambda i: timing[i].seconds))
    return sorted(choices, key=lambda i: -timing[i].seconds)[:3]
