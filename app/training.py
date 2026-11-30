"""Orchestration of one mixed-precision training step across two processes.

Protocol implemented here (one HTTP request == one synchronized step attempt):

1. **Round 1** – both process groups compute an FP32 MSE gradient per segment,
   multiply by the loss scale, and cast to FP16.  Reports from both workers are
   collected before any decision is made.  A segment whose intermediate FP32
   products/partial sums overflow between finite inputs is recovered: the
   worker redoes the arithmetic in float64 from the *FP32-converted* samples and
   parameters and, if that unscaled gradient still fits float32, keeps the
   recovered FP32 value for this round's scaling and FP16 cast.  Segments whose
   direct FP32 computation is finite keep their original result.
2. If either worker reports that an **unscaled** gradient component is not
   representable in float32 (after recovery), the step ends immediately: the
   original parameters, momentum and step are returned untouched and
   ``fp32_overflow`` lists every offending process, segment index and
   component.  No retry runs, because halving the loss scale cannot change an
   unscaled value.
3. If **either** process's scaled FP16 cast overflowed, *both* sides' scaled
   FP16 gradients for that round are discarded.  The scale is halved and
   exactly one retry round runs over the original samples.  Recovered FP32
   gradients from step 1 follow the usual reuse/recompute budgets.
4. The retry may **reuse** previously computed, unscaled FP32 gradients.  The
   number of reused segments is capped by ``reuse_segment_limit``; the reading
   points that must be recomputed are capped by ``recompute_point_limit``.  If
   the plan fits both budgets the retry *must* run; if it does not fit, the
   original training state is returned untouched.
5. If the retry still overflows FP16, the original training state is returned
   and nothing is applied.
6. When a round has both sides finite, its FP16 gradients are unscaled by that
   round's scale, averaged by sample (point-count weighted), and applied with
   exactly one momentum update; the step number advances by one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .mathcore import momentum_update, sample_weighted_average
from .schemas import (
    CalibrationParameters,
    Fp32OverflowItem,
    ProcessRoundReport,
    RetainedSample,
    RetentionReport,
    RetryLimits,
    RetryPlan,
    RoundReport,
    SampleGroup,
    TrainingRequest,
    TrainingResult,
)
from .worker import DualProcessGroup, WorkerFailure

DEFAULT_REUSE_SEGMENT_LIMIT = int(
    os.environ.get("CALIBRATION_REUSE_SEGMENT_LIMIT", "4")
)
DEFAULT_RECOMPUTE_POINT_LIMIT = int(
    os.environ.get("CALIBRATION_RECOMPUTE_POINT_LIMIT", "64")
)

__all__ = [
    "DEFAULT_RECOMPUTE_POINT_LIMIT",
    "DEFAULT_REUSE_SEGMENT_LIMIT",
    "WorkerFailure",
    "run_drill",
]


@dataclass
class SegmentValue:
    """FP32 gradient of one segment, as reported by its worker."""

    process_id: str
    segment_index: int
    points: int
    gradient_fp32: np.ndarray | None
    mode: str = "recomputed"
    fp32_overflow: tuple[str, ...] = ()
    recovered: bool = False

    @property
    def reusable(self) -> bool:
        return self.gradient_fp32 is not None and bool(
            np.all(np.isfinite(self.gradient_fp32))
        )

    @property
    def key(self) -> tuple[str, int]:
        return (self.process_id, self.segment_index)

    def as_retained(self) -> RetainedSample:
        return RetainedSample(
            process_id=self.process_id,
            segment_index=self.segment_index,
            points=self.points,
            mode="reused" if self.mode == "reused" else "recomputed",
        )


def retention_from(samples: Sequence[RetainedSample]) -> RetentionReport:
    reused = [s for s in samples if s.mode == "reused"]
    recomputed = [s for s in samples if s.mode == "recomputed"]
    return RetentionReport(
        reused=reused,
        recomputed=recomputed,
        reused_segments=len(reused),
        recomputed_segments=len(recomputed),
        recomputed_points=sum(sample.points for sample in recomputed),
    )


EMPTY_RETENTION = RetentionReport()


@dataclass
class RoundExecution:
    """Normalized result of one executed round."""

    round_number: int
    scale: float
    reports: list[dict[str, Any]]
    segments: list[SegmentValue] = field(default_factory=list)

    @property
    def overflowed(self) -> bool:
        return any(report["overflow"] for report in self.reports)

    @property
    def overflow_processes(self) -> list[str]:
        return [r["process_id"] for r in self.reports if r["overflow"]]

    @property
    def overflow_components(self) -> dict[str, list[str]]:
        return {
            r["process_id"]: list(r["overflow_components"])
            for r in self.reports
            if r["overflow"]
        }

    @property
    def fp32_overflow(self) -> list[SegmentValue]:
        return [segment for segment in self.segments if segment.fp32_overflow]

    @property
    def fp32_overflowed(self) -> bool:
        return bool(self.fp32_overflow)

    def retained(self) -> list[RetainedSample]:
        return [segment.as_retained() for segment in self.segments]

    def retention(self) -> RetentionReport:
        return retention_from(self.retained())


# ---------------------------------------------------------------------------
# Worker interaction
# ---------------------------------------------------------------------------
def _payload(
    group: SampleGroup,
    parameters: list[float],
    scale: float,
    reuse: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "process_id": group.process_id,
        "parameters": parameters,
        "scale": scale,
        "segments": [
            {
                "index": index,
                "readings": segment.readings,
                "calibrations": segment.calibrations,
            }
            for index, segment in enumerate(group.segments)
        ],
        "reuse": reuse,
    }


def _execute_round(
    workers: DualProcessGroup,
    groups: Sequence[SampleGroup],
    parameters: list[float],
    scale: float,
    round_number: int,
    reuse: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> RoundExecution:
    reuse = reuse or {}
    payloads = [
        _payload(group, parameters, scale, reuse.get(group.process_id, {}))
        for group in groups
    ]
    reports = workers.run_round(payloads)
    segments: list[SegmentValue] = []
    for report in reports:
        for segment in report["segments"]:
            gradient = segment["gradient_fp32"]
            segments.append(
                SegmentValue(
                    process_id=segment["process_id"],
                    segment_index=int(segment["segment_index"]),
                    points=int(segment["points"]),
                    gradient_fp32=(
                        None
                        if gradient is None
                        else np.asarray(gradient, dtype=np.float32)
                    ),
                    mode=segment["mode"],
                    fp32_overflow=tuple(segment.get("fp32_overflow", ())),
                    recovered=bool(segment.get("recovered", False)),
                )
            )
    return RoundExecution(
        round_number=round_number, scale=scale, reports=reports, segments=segments
    )


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _fp32_overflow_items(
    execution: RoundExecution,
) -> list[Fp32OverflowItem]:
    return [
        Fp32OverflowItem(
            process_id=segment.process_id,
            segment_index=segment.segment_index,
            components=list(segment.fp32_overflow),
        )
        for segment in execution.fp32_overflow
    ]


def _round_report(
    execution: RoundExecution,
    *,
    outcome: str,
    discarded: bool,
    plan: RetryPlan | None = None,
) -> RoundReport:
    process_reports = []
    for report in execution.reports:
        process_reports.append(
            ProcessRoundReport(
                process_id=report["process_id"],
                worker_pid=int(report["worker_pid"]),
                segment_count=len(report["segments"]),
                overflowed=bool(report["overflow"]),
                overflow_components=list(report["overflow_components"]),
                reused_segments=sorted(
                    int(s["segment_index"])
                    for s in report["segments"]
                    if s["mode"] == "reused"
                ),
                recomputed_segments=sorted(
                    int(s["segment_index"])
                    for s in report["segments"]
                    if s["mode"] == "recomputed"
                ),
                recomputed_points=sum(
                    int(s["points"])
                    for s in report["segments"]
                    if s["mode"] == "recomputed"
                ),
                fp32_overflow=[
                    Fp32OverflowItem(
                        process_id=report["process_id"],
                        segment_index=int(s["segment_index"]),
                        components=list(s["fp32_overflow"]),
                    )
                    for s in report["segments"]
                    if s["fp32_overflow"]
                ],
                recovered_segments=sorted(
                    int(s["segment_index"])
                    for s in report["segments"]
                    if s.get("recovered", False)
                ),
            )
        )
    return RoundReport(
        round=execution.round_number,
        scale=execution.scale,
        executed=True,
        outcome=outcome,  # type: ignore[arg-type]
        overflowed=execution.overflowed,
        overflow_processes=execution.overflow_processes,
        discarded=discarded,
        processes=process_reports,
        retention=execution.retention(),
        planned=plan,
        fp32_overflow=_fp32_overflow_items(execution),
    )


def _skipped_round(
    first: RoundExecution, plan: RetryPlan, retry_scale: float
) -> RoundReport:
    """Report the retry that budget rules forbade from running."""
    return RoundReport(
        round=2,
        scale=retry_scale,
        executed=False,
        outcome="skipped_budget",
        overflowed=None,
        overflow_processes=[],
        discarded=True,
        processes=[],
        retention=EMPTY_RETENTION,
        planned=plan,
    )


# ---------------------------------------------------------------------------
# Retry planning
# ---------------------------------------------------------------------------
def plan_retry(
    execution: RoundExecution, limits: RetryLimits
) -> tuple[RetryPlan, dict[str, dict[str, dict[str, Any]]]]:
    """Decide which unscaled FP32 gradients the retry may carry over.

    Reuse is greedy by point count: larger segments save more recompute work.
    Non-finite FP32 gradients are never reused (they cannot help).  If the
    recompute load after this best-effort choice exceeds the point budget, no
    other reuse selection could fit either, so the plan is marked out of
    budget and the retry is not attempted.
    """
    reusable = [s for s in execution.segments if s.reusable]
    reusable.sort(key=lambda s: (-s.points, s.process_id, s.segment_index))
    chosen = reusable[: max(0, limits.reuse_segment_limit)]
    chosen_keys = {s.key for s in chosen}

    reused: list[RetainedSample] = []
    recomputed: list[RetainedSample] = []
    reuse_payload: dict[str, dict[str, dict[str, Any]]] = {}
    for segment in execution.segments:
        if segment.key in chosen_keys:
            reused.append(
                RetainedSample(
                    process_id=segment.process_id,
                    segment_index=segment.segment_index,
                    points=segment.points,
                    mode="reused",
                )
            )
            reuse_payload.setdefault(segment.process_id, {})[
                str(segment.segment_index)
            ] = {
                "gradient_fp32": [float(v) for v in segment.gradient_fp32],
                # Keep reporting that the reused value was recovered in round 1.
                "recovered": segment.recovered,
            }
        else:
            recomputed.append(
                RetainedSample(
                    process_id=segment.process_id,
                    segment_index=segment.segment_index,
                    points=segment.points,
                    mode="recomputed",
                )
            )

    recomputed_points = sum(sample.points for sample in recomputed)
    plan = RetryPlan(
        reused=reused,
        recomputed=recomputed,
        recomputed_points=recomputed_points,
        within_budgets=recomputed_points <= limits.recompute_point_limit,
    )
    return plan, reuse_payload


def _forced_plan(execution: RoundExecution) -> RetryPlan:
    """Plan used for reporting when nothing may be reused (budget exceeded)."""
    samples = [
        RetainedSample(
            process_id=s.process_id,
            segment_index=s.segment_index,
            points=s.points,
            mode="recomputed",
        )
        for s in execution.segments
    ]
    return RetryPlan(
        reused=[],
        recomputed=samples,
        recomputed_points=sum(s.points for s in samples),
        within_budgets=False,
    )


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------
def _apply_update(
    request: TrainingRequest, execution: RoundExecution
) -> tuple[list[float], list[float], list[float]]:
    """Unscale this round's gradients, average by sample, apply momentum once."""
    gradients: list[np.ndarray] = []
    sizes: list[int] = []
    for report in execution.reports:
        for segment in report["segments"]:
            raw = segment["scaled_fp16"]
            if raw is None:
                raise ValueError(
                    "refusing to apply a segment whose FP32 gradient is not representable"
                )
            fp16 = np.asarray(raw, dtype=np.float16)
            if not np.all(np.isfinite(fp16)):
                raise ValueError("refusing to apply a gradient that overflowed FP16")
            unscaled = fp16.astype(np.float32) / np.float32(execution.scale)
            if not np.all(np.isfinite(unscaled)):
                raise ValueError("unscaled gradient is not finite")
            gradients.append(unscaled)
            sizes.append(int(segment["points"]))
    gradient = sample_weighted_average(gradients, sizes)
    parameters, momentum = momentum_update(
        request.parameters.as_list(),
        request.momentum.as_list(),
        gradient,
        learning_rate=request.learning_rate,
        momentum_coefficient=request.momentum_coefficient,
    )
    return parameters, momentum, gradient.tolist()


def _calibration(values: Sequence[float]) -> CalibrationParameters:
    return CalibrationParameters(slope=float(values[0]), intercept=float(values[1]))


def _retry_scale(scale: float) -> float:
    return scale / 2.0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_drill(request: TrainingRequest, fallback_limits: RetryLimits) -> TrainingResult:
    """Execute the two-process mixed-precision drill and return the outcome."""
    limits = (
        request.retry_limits if request.retry_limits is not None else fallback_limits
    )
    original_parameters = request.parameters.as_list()
    original_momentum = request.momentum.as_list()
    original_step = request.step
    groups = request.processes
    rounds: list[RoundReport] = []

    def rolled_back(status: str, overflow: list[Fp32OverflowItem] | None = None):
        return TrainingResult(
            status=status,  # type: ignore[arg-type]
            step=original_step,
            parameters=_calibration(original_parameters),
            momentum=_calibration(original_momentum),
            gradient=None,
            rounds=rounds,
            retention=EMPTY_RETENTION,
            retry_limits=limits,
            applied_round=None,
            state_restored=True,
            fp32_overflow=overflow or [],
        )

    def updated(status: str, execution: RoundExecution) -> TrainingResult:
        parameters, momentum, gradient = _apply_update(request, execution)
        return TrainingResult(
            status=status,  # type: ignore[arg-type]
            step=original_step + 1,
            parameters=_calibration(parameters),
            momentum=_calibration(momentum),
            gradient=_calibration(gradient),
            rounds=rounds,
            retention=execution.retention(),
            retry_limits=limits,
            applied_round=execution.round_number,
            state_restored=False,
            fp32_overflow=[],
        )

    with DualProcessGroup([group.process_id for group in groups]) as workers:
        first = _execute_round(
            workers, groups, original_parameters, float(request.scale), round_number=1
        )

        # The unscaled gradient itself may not fit float32.  That is not a
        # loss-scale problem: halving the scale cannot help, so the step ends
        # immediately with the original state and the offending triples.
        if first.fp32_overflowed:
            rounds.append(
                _round_report(
                    first, outcome="rolled_back_fp32_overflow", discarded=True
                )
            )
            return rolled_back("rolled_back_fp32_overflow", _fp32_overflow_items(first))

        if not first.overflowed:
            rounds.append(_round_report(first, outcome="applied", discarded=False))
            return updated("updated", first)

        # Either side overflowed: both sides discard this round's FP16 gradients.
        rounds.append(
            _round_report(first, outcome="discarded_overflow", discarded=True)
        )

        plan, reuse_payload = plan_retry(first, limits)
        retry_scale = _retry_scale(first.scale)
        if not plan.within_budgets:
            rounds.append(_skipped_round(first, plan, retry_scale))
            return rolled_back("rolled_back_retry_budget")

        second = _execute_round(
            workers,
            groups,
            original_parameters,
            retry_scale,
            round_number=2,
            reuse=reuse_payload,
        )
        if second.fp32_overflowed:
            # Defensive: recomputation is deterministic and round 1 already
            # rejected an unscaled value outside FP32, so a recomputed segment
            # should not reach this.  Reused gradients were checked when first
            # computed.  If it ever happens, still end the step immediately.
            rounds.append(
                _round_report(
                    second,
                    outcome="rolled_back_fp32_overflow",
                    discarded=True,
                    plan=plan,
                )
            )
            return rolled_back(
                "rolled_back_fp32_overflow", _fp32_overflow_items(second)
            )
        if second.overflowed:
            rounds.append(
                _round_report(
                    second, outcome="rolled_back_overflow", discarded=True, plan=plan
                )
            )
            return rolled_back("rolled_back_overflow")

        rounds.append(
            _round_report(second, outcome="applied", discarded=False, plan=plan)
        )
        return updated("updated_after_retry", second)
