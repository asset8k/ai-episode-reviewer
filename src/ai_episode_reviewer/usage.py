"""Per-review cost accounting. The ledger is owned by a single asyncio loop."""

import base64
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from math import ceil

logger = logging.getLogger("uvicorn.error")
TARGET_USD = Decimal("0.20")
# Protect the last fraction of a cent against rounding and token estimation error.
HEADROOM = Decimal("0.002")

# Standard, uncached USD per million tokens.
LUNA = "gpt-6-luna"
TERRA = "gpt-6.1-terra"
ASTRA = "gpt-6.3-astra"
TRANSCRIBE = "gpt-transcribe"
RATES = {
    LUNA: (Decimal("0.10"), Decimal("0.50")),
    TERRA: (Decimal("1.00"), Decimal("5.00")),
    ASTRA: (Decimal("8.00"), Decimal("40.00")),
}


def token_cost(model: str, inputs: int, outputs: int, audio_tokens: int = 0) -> Decimal:
    if min(inputs, outputs, audio_tokens) < 0 or audio_tokens > inputs:
        raise ValueError("Invalid token count")
    rate_in, rate_out = RATES[model]
    if model in (LUNA, TERRA) and inputs > 272_000:
        rate_in *= 2
        rate_out *= Decimal("1.5")
    # Audio context tokens cost twice the ordinary rate.
    return (rate_in * (inputs + audio_tokens) + rate_out * outputs) / 1_000_000


def transcription_cost(seconds: float) -> Decimal:
    if seconds <= 0:
        raise ValueError("Invalid audio duration")
    return Decimal(str(seconds)) * Decimal("0.0045") / 60


def _image_tokens(part: dict) -> int:
    # Read only the baseline JPEG header from our in-memory OpenCV encodings.
    # Portrait frames, paired crops and three-up boards have different costs.
    low = part.get("detail") == "low"
    fallback = 340 if low else 1180  # 512 and 960 px square respectively
    url = part["image_url"]
    if not url.startswith("data:image/jpeg;base64,"):
        return fallback
    try:
        header = base64.b64decode(url[23 : 23 + 1024])
    except ValueError:
        return fallback
    marker = header.find(b"\xff\xc0\x00\x11\x08")
    if marker < 0 or marker + 9 > len(header):
        return fallback
    h = int.from_bytes(header[marker + 5 : marker + 7])
    w = int.from_bytes(header[marker + 7 : marker + 9])
    if not w or not h:
        return fallback
    scale = min(1, 512 / max(w, h)) if low else 1
    patches = ceil(w * scale / 32) * ceil(h * scale / 32)
    return ceil(1.3 * patches) + 12


def estimate_request(
    model: str,
    parts: list[dict],
    max_tokens: int,
    *,
    schema: dict | None = None,
    audio_tokens: int = 0,
) -> Decimal:
    """Reserve the full output ceiling and a padded estimate of the input."""
    inputs = 128 + audio_tokens
    if schema:
        inputs += ceil(len(json.dumps(schema).encode()) / 2.5)
    for part in parts:
        inputs += 8
        if part["type"] == "input_text":
            text = part["text"]
            # Non-ASCII text can encode much less densely than English.
            inputs += ceil(len(text) / 2.5) + len(text.encode()) - len(text)
        elif part["type"] == "input_image":
            inputs += _image_tokens(part)
        elif part["type"] != "input_audio" or not audio_tokens:
            raise ValueError("Unpriced review input")
    return token_cost(model, inputs, max_tokens, audio_tokens)


@dataclass(frozen=True)
class Charge:
    model: str
    usd: Decimal
    input_tokens: int = 0
    output_tokens: int = 0
    audio_seconds: float = 0


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    """One ledger per episode, including concurrent and uncertain requests."""

    charges: list[Charge] = field(default_factory=list)
    pending: Decimal = Decimal(0)
    uncertain: Decimal = Decimal(0)

    @property
    def estimated_usd(self) -> Decimal:
        return sum((line.usd for line in self.charges), Decimal(0))

    @property
    def remaining_usd(self) -> Decimal:
        return max(
            Decimal(0),
            TARGET_USD - HEADROOM - self.estimated_usd - self.pending - self.uncertain,
        )

    @contextmanager
    def reserve(self, amount: Decimal):
        # No await between reading and reserving. A peer cannot spend this allowance.
        if amount < 0 or amount > self.remaining_usd:
            raise BudgetExceeded("Review cost limit reached")
        self.pending += amount
        try:
            yield
        finally:
            self.pending -= amount

    def tokens(
        self, model: str, inputs: int, outputs: int, *, audio_tokens: int = 0
    ) -> None:
        usd = token_cost(model, inputs, outputs, audio_tokens)
        self._record(Charge(model, usd, inputs, outputs))

    def audio(self, seconds: float) -> None:
        self._record(
            Charge(TRANSCRIBE, transcription_cost(seconds), audio_seconds=seconds)
        )

    def _record(self, charge: Charge) -> None:
        self.charges.append(charge)
        logger.info("Usage %s total_usd=%s", charge, self.estimated_usd)
