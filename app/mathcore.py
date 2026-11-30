"""Pure numeric kernels for the mixed-precision calibration drill.

These helpers carry no global state: the API process and the per-round worker
processes import the same functions.  The FP32 gradient is computed with
NumPy float32; the FP16 copy is produced by an explicit cast, which is where
overflow is observed (``inf`` in float16).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

FP16_MAX = float(np.finfo(np.float16).max)
FP32_MAX = float(np.finfo(np.float32).max)
COMPONENT_NAMES = ("slope", "intercept")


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

    All arithmetic, including the reductions, is float32.
    """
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
