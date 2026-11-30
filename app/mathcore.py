"""Pure numeric kernels for the mixed-precision calibration drill.

These helpers carry no global state: the API process and the per-round worker
processes import the same functions.  The FP32 gradient is computed with
NumPy float32; when intermediate products or partial sums overflow between
finite inputs, :func:`compute_segment_gradient` recovers the result in float64
from the already FP32-converted inputs.  The FP16 copy is produced by an
explicit cast, which is where loss-scale overflow is observed (``inf`` in
float16).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

FP16_MAX = float(np.finfo(np.float16).max)
FP32_MAX = float(np.finfo(np.float32).max)
COMPONENT_NAMES = ("slope", "intercept")


@dataclass(frozen=True)
class GradientComputation:
    """Outcome of one segment's FP32 MSE gradient computation.

    ``gradient_fp32`` is the gradient to use for this round.  It is ``None``
    only when the segment's true (unscaled) gradient is not representable in
    float32, which is a terminal condition for the training step.  ``recovered``
    marks values that had to be recomputed in float64 because the direct FP32
    arithmetic overflowed between finite inputs; in that case they are rounded
    back to float32 before use.
    """

    gradient_fp32: np.ndarray | None
    compute_overflow: bool
    recovered: bool
    fp32_overflow: tuple[str, ...] = ()

    @property
    def has_fp32_overflow(self) -> bool:
        return bool(self.fp32_overflow)


def data_to_fp32_vector(values: Any, *, field: str) -> np.ndarray:
    """Convert one numeric series to a finite float32 vector or raise."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{field} must be a non-empty 1-D series")
    if not np.all(np.isfinite(arr)) or np.any(np.abs(arr) > FP32_MAX):
        raise ValueError(f"{field} contains values that are not finite float32")
    return arr.astype(np.float32)


def linear_mse_gradient(
    readings: np.ndarray,
    calibrations: np.ndarray,
    slope: float,
    intercept: float,
) -> np.ndarray:
    """FP32 MSE gradient of ``calibration ~= slope * reading + intercept``.

    For a segment of ``N`` points::

        resid_i   = slope * x_i + intercept - y_i
        d/dslope  = 2/N * sum(resid_i * x_i)      -> g[0]
        d/dbias   = 2/N * sum(resid_i)            -> g[1]

    All arithmetic, including the reductions, is float32.  A segment whose
    terms cancel may overflow an individual product or a partial sum even
    though the final gradient is small; :func:`compute_segment_gradient`
    handles that case by recovering the result in float64.
    """
    return _raw_fp32_gradient(readings, calibrations, slope, intercept)


def _raw_fp32_gradient(
    readings: np.ndarray,
    calibrations: np.ndarray,
    slope: float,
    intercept: float,
) -> np.ndarray:
    if readings.shape != calibrations.shape:
        raise ValueError("readings and calibrations must have the same length")
    if readings.ndim != 1 or readings.size == 0:
        raise ValueError("a segment must be a non-empty 1-D series")

    n = readings.size
    x = readings.astype(np.float32, copy=False)
    y = calibrations.astype(np.float32, copy=False)
    w = np.float32(slope)
    b = np.float32(intercept)

    with np.errstate(over="ignore", invalid="ignore"):
        residual = (w * x + b) - y
        g_slope = np.float32(2.0 / n) * np.sum(residual * x, dtype=np.float32)
        g_bias = np.float32(2.0 / n) * np.sum(residual, dtype=np.float32)
    return np.array([g_slope, g_bias], dtype=np.float32)


def compute_segment_gradient(
    readings: np.ndarray,
    calibrations: np.ndarray,
    slope: float,
    intercept: float,
) -> GradientComputation:
    """Compute one segment's MSE gradient, recovering FP32 intermediate overflow.

    The direct float32 computation is kept whenever it is finite.  If any
    component is non-finite, the segment is recomputed in float64 from the
    **float32-converted** readings, calibrations, slope and intercept.  This
    recovers the mathematically correct gradient of the FP32 inputs when only
    intermediate products or partial sums overflowed (for example when large
    positive and negative terms cancel and the true gradient is zero).

    A recovered component that is still non-finite or outside the float32
    range is not representable; the result then carries ``gradient_fp32=None``
    and names the offending components, and the step must be rolled back.
    """
    if readings.shape != calibrations.shape:
        raise ValueError("readings and calibrations must have the same length")
    if readings.ndim != 1 or readings.size == 0:
        raise ValueError("a segment must be a non-empty 1-D series")

    direct = _raw_fp32_gradient(readings, calibrations, slope, intercept)
    if bool(np.all(np.isfinite(direct))):
        return GradientComputation(
            gradient_fp32=direct, compute_overflow=False, recovered=False
        )

    # Intermediate overflow: redo the same arithmetic on the same FP32 inputs,
    # but in float64 so products and reductions cannot overflow.
    x = readings.astype(np.float32, copy=False).astype(np.float64)
    y = calibrations.astype(np.float32, copy=False).astype(np.float64)
    w = np.float64(np.float32(slope))
    b = np.float64(np.float32(intercept))
    n = x.size
    with np.errstate(over="ignore", invalid="ignore"):
        residual = (w * x + b) - y
        recovered = np.array(
            [
                (2.0 / n) * np.sum(residual * x, dtype=np.float64),
                (2.0 / n) * np.sum(residual, dtype=np.float64),
            ],
            dtype=np.float64,
        )

    out_of_range = tuple(
        COMPONENT_NAMES[i] if i < len(COMPONENT_NAMES) else str(i)
        for i, value in enumerate(recovered)
        if not np.isfinite(value) or abs(float(value)) > FP32_MAX
    )
    if out_of_range:
        return GradientComputation(
            gradient_fp32=None,
            compute_overflow=True,
            recovered=False,
            fp32_overflow=out_of_range,
        )
    return GradientComputation(
        gradient_fp32=recovered.astype(np.float32),
        compute_overflow=True,
        recovered=True,
    )


def scale_to_fp16(
    gradient_fp32: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(scaled_fp16, scaled_fp32)`` for one segment gradient.

    The multiplication happens in float32, then the result is cast to float16.
    Values outside the float16 range become ``inf``; callers detect those with
    :func:`has_overflow`.
    """
    g = np.asarray(gradient_fp32, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        factor = np.float32(scale)
        scaled_fp32 = g * factor
        scaled_fp16 = scaled_fp32.astype(np.float16)
    return scaled_fp16, scaled_fp32


def overflow_mask(values_fp16: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(np.asarray(values_fp16, dtype=np.float16))


def has_overflow(values_fp16: np.ndarray) -> bool:
    return bool(np.any(overflow_mask(values_fp16)))


def overflow_components(values_fp16: np.ndarray) -> list[str]:
    """Names of the gradient components that became non-finite in FP16."""
    mask = overflow_mask(values_fp16)
    return [
        COMPONENT_NAMES[i] if i < len(COMPONENT_NAMES) else str(i)
        for i, bad in enumerate(mask)
        if bad
    ]


def unscale_fp16(values_fp16: np.ndarray, scale: float) -> np.ndarray:
    """FP16 -> FP32, then divide by the round scale (float32 arithmetic)."""
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(values_fp16, dtype=np.float32)
        return values / np.float32(scale)


def sample_weighted_average(
    segment_gradients: Sequence[np.ndarray], segment_sizes: Sequence[int]
) -> np.ndarray:
    """Average segment gradients weighted by each segment's point count.

    A segment gradient is ``(2/N) * sum(sample gradients)``; multiplying it by
    ``N`` recovers the sample sum, so dividing the grand sum by the total point
    count is exactly "average by sample".
    """
    if len(segment_gradients) != len(segment_sizes) or not segment_gradients:
        raise ValueError("need one gradient and one size per segment")
    total = np.zeros(2, dtype=np.float64)
    points = 0
    for gradient, size in zip(segment_gradients, segment_sizes):
        if size <= 0:
            raise ValueError("segment sizes must be positive")
        total += np.asarray(gradient, dtype=np.float64) * float(size)
        points += int(size)
    return total / float(points)


def momentum_update(
    parameters: Sequence[float],
    momentum: Sequence[float],
    gradient: Sequence[float],
    *,
    learning_rate: float,
    momentum_coefficient: float,
) -> tuple[list[float], list[float]]:
    """One SGD-with-momentum update.

    ``velocity <- mu * velocity + gradient`` and
    ``parameters <- parameters - learning_rate * velocity``.
    """
    theta = np.asarray(parameters, dtype=np.float64)
    velocity = np.asarray(momentum, dtype=np.float64)
    grad = np.asarray(gradient, dtype=np.float64)
    if theta.shape != velocity.shape or theta.shape != grad.shape:
        raise ValueError("parameters, momentum and gradient must have equal shapes")

    velocity_next = momentum_coefficient * velocity + grad
    theta_next = theta - learning_rate * velocity_next
    return theta_next.tolist(), velocity_next.tolist()
