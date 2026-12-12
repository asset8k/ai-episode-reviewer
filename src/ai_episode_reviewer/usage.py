import logging
from dataclasses import dataclass, field
from decimal import Decimal

logger = logging.getLogger("uvicorn.error")
TARGET_USD = Decimal("0.10")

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


@dataclass(frozen=True)
class Charge:
    model: str
    usd: Decimal
    input_tokens: int = 0
    output_tokens: int = 0
    audio_seconds: float = 0


@dataclass
class Usage:
    """One ledger per episode, including any additional verification calls."""

    charges: list[Charge] = field(default_factory=list)

    @property
    def estimated_usd(self) -> Decimal:
        return sum((line.usd for line in self.charges), Decimal(0))

    def tokens(
        self, model: str, inputs: int, outputs: int, *, audio_tokens: int = 0
    ) -> None:
        if min(inputs, outputs, audio_tokens) < 0 or audio_tokens > inputs:
            raise ValueError("Invalid token count")
        rate_in, rate_out = RATES[model]
        if model in (LUNA, TERRA) and inputs > 272_000:
            rate_in *= 2
            rate_out *= Decimal("1.5")
        # Audio context tokens cost twice the ordinary rate.
        usd = (rate_in * (inputs + audio_tokens) + rate_out * outputs) / 1_000_000
        self._record(Charge(model, usd, inputs, outputs))

    def audio(self, seconds: float) -> None:
        if seconds <= 0:
            raise ValueError("Invalid audio duration")
        usd = Decimal(str(seconds)) * Decimal("0.0045") / 60
        self._record(Charge(TRANSCRIBE, usd, audio_seconds=seconds))

    def _record(self, charge: Charge) -> None:
        self.charges.append(charge)
        logger.info("Usage %s total_usd=%s", charge, self.estimated_usd)
