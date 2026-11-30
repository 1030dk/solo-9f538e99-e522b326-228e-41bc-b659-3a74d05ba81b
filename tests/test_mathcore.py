"""Unit tests for the numeric kernels (no worker processes involved)."""

from __future__ import annotations

import numpy as np
import pytest

from app.mathcore import (
    FP16_MAX,
    has_overflow,
    linear_mse_gradient,
    momentum_update,
    overflow_components,
    sample_weighted_average,
    scale_to_fp16,
    unscale_fp16,
)


def test_gradient_matches_analytic_value() -> None:
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    # slope=0, intercept=0 -> resid = -y
    g = linear_mse_gradient(x, y, 0.0, 0.0)
    assert g.dtype == np.float32
    assert g[0] == pytest.approx(-2 * (1 * 2 + 2 * 4 + 3 * 6) / 3)
    assert g[1] == pytest.approx(-2 * (2 + 4 + 6) / 3)


def test_gradient_is_zero_at_perfect_fit() -> None:
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y = 2.0 * x + 0.5
    g = linear_mse_gradient(x, y, 2.0, 0.5)
    assert np.allclose(g, 0.0, atol=1e-6)


def test_scale_crosses_fp16_boundary() -> None:
    g = np.array([20000.0, -1.0], dtype=np.float32)
    fp16, scaled = scale_to_fp16(g, 4.0)
    assert scaled[0] == pytest.approx(80000.0)
    assert not np.isfinite(fp16[0])
    assert has_overflow(fp16)
    assert overflow_components(fp16) == ["slope"]


def test_scale_at_fp16_max_is_finite() -> None:
    g = np.array([FP16_MAX], dtype=np.float32)
    fp16, _ = scale_to_fp16(g, 1.0)
    assert np.isfinite(fp16[0])


def test_unscale_round_trips_fp16() -> None:
    g = np.array([12.5, -3.25], dtype=np.float32)
    fp16, _ = scale_to_fp16(g, 0.5)
    recovered = unscale_fp16(fp16, 0.5)
    assert np.allclose(recovered, g)


def test_sample_weighted_average_is_point_weighted() -> None:
    # Per-segment gradients are already MSE (divided by segment size).
    g_a = np.array([1.0, 1.0])  # 3 points
    g_b = np.array([3.0, 3.0])  # 1 point
    avg = sample_weighted_average([g_a, g_b], [3, 1])
    assert np.allclose(avg, [1.5, 1.5])


def test_momentum_update_one_step() -> None:
    params, momentum = momentum_update(
        [1.0, 0.0], [0.5, -0.5], [2.0, 1.0], learning_rate=0.1, momentum_coefficient=0.9
    )
    # velocity = 0.9 * 0.5 + 2.0 = 2.45 ; params = 1.0 - 0.1 * 2.45
    assert params[0] == pytest.approx(0.755)
    assert momentum[0] == pytest.approx(2.45)
    # velocity = 0.9 * -0.5 + 1.0 = 0.55 ; params = 0.0 - 0.1 * 0.55
    assert params[1] == pytest.approx(-0.055)
    assert momentum[1] == pytest.approx(0.55)
