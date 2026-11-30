"""Request/response schemas for the calibration drill API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FP32_MAX = 3.4028234663852886e38

RoundOutcome = Literal[
    "applied",
    "discarded_overflow",
    "rolled_back_overflow",
    "rolled_back_fp32_overflow",
    "skipped_budget",
]
Status = Literal[
    "updated",
    "updated_after_retry",
    "rolled_back_retry_budget",
    "rolled_back_overflow",
    "rolled_back_fp32_overflow",
]
SegmentMode = Literal["reused", "recomputed"]


def _check_finite_float32(values: list[float], field: str) -> None:
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"{field} must contain only finite numbers")
        if abs(value) > FP32_MAX:
            raise ValueError(f"{field} contains a value outside the float32 range")


class CalibrationParameters(BaseModel):
    """The two calibration coefficients (or momentum buffers) of the model."""

    model_config = ConfigDict(extra="forbid")

    slope: float
    intercept: float

    @field_validator("slope", "intercept")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        if abs(value) > FP32_MAX:
            raise ValueError("value must fit in float32")
        return value

    def as_list(self) -> list[float]:
        return [float(self.slope), float(self.intercept)]


class SampleSegment(BaseModel):
    """One calibration sample segment: readings paired with target values."""

    model_config = ConfigDict(extra="forbid")

    readings: list[float] = Field(min_length=1)
    calibrations: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _same_length(self) -> "SampleSegment":
        if len(self.readings) != len(self.calibrations):
            raise ValueError(
                "readings and calibrations of a segment must have equal length"
            )
        _check_finite_float32(self.readings, "readings")
        _check_finite_float32(self.calibrations, "calibrations")
        return self

    @property
    def points(self) -> int:
        return len(self.readings)


class SampleGroup(BaseModel):
    """The samples owned by one training process (one sensor side)."""

    model_config = ConfigDict(extra="forbid")

    process_id: str = Field(min_length=1, max_length=64)
    segments: list[SampleSegment] = Field(min_length=1)

    @field_validator("process_id")
    @classmethod
    def _clean_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("process_id must not be blank")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("process_id must not contain whitespace")
        return cleaned


class RetryLimits(BaseModel):
    """Budgets that bound what a retry round may reuse or recompute."""

    model_config = ConfigDict(extra="forbid")

    reuse_segment_limit: int = Field(
        ge=0,
        description="Max number of cached segments whose unscaled FP32 gradients "
        "may be carried across rounds.",
    )
    recompute_point_limit: int = Field(
        ge=0,
        description="Max number of reading points whose gradients may be "
        "recomputed during the retry.",
    )


REQUEST_EXAMPLE = {
    "processes": [
        {
            "process_id": "sensor-a",
            "segments": [
                {
                    "readings": [1.0, 2.0, 3.0, 4.0],
                    "calibrations": [2.1, 4.2, 5.9, 8.1],
                },
                {
                    "readings": [5.0, 6.0],
                    "calibrations": [10.2, 11.8],
                },
            ],
        },
        {
            "process_id": "sensor-b",
            "segments": [
                {
                    "readings": [1.5, 2.5, 3.5],
                    "calibrations": [3.0, 5.1, 6.8],
                },
            ],
        },
    ],
    "parameters": {"slope": 1.0, "intercept": 0.0},
    "momentum": {"slope": 0.0, "intercept": 0.0},
    "step": 12,
    "scale": 8.0,
}


class TrainingRequest(BaseModel):
    """A single mixed-precision training step, synchronized across two processes."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [REQUEST_EXAMPLE]},
    )

    processes: list[SampleGroup] = Field(
        min_length=2,
        max_length=2,
        description="Exactly two sample groups, one per training process.",
    )
    parameters: CalibrationParameters = Field(
        description="Current calibration parameters (slope, intercept)."
    )
    momentum: CalibrationParameters = Field(
        description="Current SGD momentum buffers (slope, intercept)."
    )
    step: int = Field(ge=0, description="Current global step number.")
    scale: float = Field(
        gt=0,
        description="Loss-scale factor applied before the FP16 cast.",
    )
    learning_rate: float = Field(default=0.01, gt=0)
    momentum_coefficient: float = Field(default=0.9, ge=0, lt=1)
    retry_limits: RetryLimits | None = Field(
        default=None,
        description="Optional per-request retry budgets; falls back to server "
        "configuration when omitted.",
    )

    @field_validator("scale")
    @classmethod
    def _scale_range(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("scale must be a positive finite number")
        if value < 1e-30 or value > 1e30:
            raise ValueError("scale must be between 1e-30 and 1e30")
        return value

    @model_validator(mode="after")
    def _distinct_processes(self) -> "TrainingRequest":
        ids = [group.process_id for group in self.processes]
        if len(set(ids)) != len(ids):
            raise ValueError("the two process_id values must be distinct")
        return self


class Fp32OverflowItem(BaseModel):
    """One segment component whose unscaled gradient does not fit float32."""

    process_id: str
    segment_index: int
    components: list[str]


class ProcessRoundReport(BaseModel):
    process_id: str
    worker_pid: int
    segment_count: int
    overflowed: bool
    overflow_components: list[str]
    reused_segments: list[int]
    recomputed_segments: list[int]
    recomputed_points: int
    fp32_overflow: list[Fp32OverflowItem] = Field(
        default_factory=list,
        description="Segments/components whose unscaled gradient does not fit "
        "in float32; any entry rolls the step back.",
    )
    recovered_segments: list[int] = Field(
        default_factory=list,
        description="Segments whose FP32 intermediate overflow was recovered "
        "in float64 and then used as a float32 gradient.",
    )


class RetainedSample(BaseModel):
    process_id: str
    segment_index: int
    points: int
    mode: SegmentMode


class RetryPlan(BaseModel):
    reused: list[RetainedSample]
    recomputed: list[RetainedSample]
    recomputed_points: int
    within_budgets: bool


class RetentionReport(BaseModel):
    reused: list[RetainedSample] = Field(default_factory=list)
    recomputed: list[RetainedSample] = Field(default_factory=list)
    reused_segments: int = 0
    recomputed_segments: int = 0
    recomputed_points: int = 0


class RoundReport(BaseModel):
    round: int
    scale: float
    executed: bool
    outcome: RoundOutcome
    overflowed: bool | None
    overflow_processes: list[str]
    discarded: bool
    processes: list[ProcessRoundReport]
    retention: RetentionReport
    planned: RetryPlan | None = None
    fp32_overflow: list[Fp32OverflowItem] = Field(
        default_factory=list,
        description="All (process, segment, component) triples whose unscaled "
        "gradient does not fit float32 in this round.",
    )


class TrainingResult(BaseModel):
    status: Status
    step: int
    parameters: CalibrationParameters
    momentum: CalibrationParameters
    gradient: CalibrationParameters | None = Field(
        default=None,
        description="The unscaled, sample-averaged gradient that was applied.",
    )
    rounds: list[RoundReport]
    retention: RetentionReport = Field(
        description="Samples actually retained for the returned state. Empty "
        "when the original state was restored."
    )
    retry_limits: RetryLimits
    applied_round: int | None
    state_restored: bool
    fp32_overflow: list[Fp32OverflowItem] = Field(
        default_factory=list,
        description="All (process, segment, component) triples whose unscaled "
        "gradient does not fit float32. Non-empty only when the step rolled "
        "back for that reason.",
    )


class HealthResponse(BaseModel):
    status: str
    fp16_max: float
    retry_limits: RetryLimits
