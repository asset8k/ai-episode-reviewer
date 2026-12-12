from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )


Category = Literal[
    "character_consistency", "continuity", "visual_defects", "audio", "story"
]


class Issue(Schema):
    timestamp: float = Field(
        ge=0, description="Seconds from the start of the uploaded cut"
    )
    category: Category
    description: str = Field(min_length=1, max_length=500)
    severity: Literal["critical", "minor"]


class Review(Schema):
    duration_seconds: float = Field(gt=0)
    issues: list[Issue]

    @model_validator(mode="after")
    def check_timestamps(self) -> Self:
        if any(issue.timestamp >= self.duration_seconds for issue in self.issues):
            raise ValueError("Issue outside the video timeline")
        return self


class Clip(Schema):
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        if self.end <= self.start:
            raise ValueError("Expected a positive clip duration")
        return self


class Transcript(Clip):
    """Timestamps refer to the audio window, not individual words."""

    text: str
