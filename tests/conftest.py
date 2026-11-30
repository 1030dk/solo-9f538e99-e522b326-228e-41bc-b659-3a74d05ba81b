"""Shared fixtures and helpers for the calibration drill tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def segment(readings: list[float], calibrations: list[float]) -> dict[str, Any]:
    return {"readings": readings, "calibrations": calibrations}


def base_request(**overrides: Any) -> dict[str, Any]:
    """A finite request that updates cleanly in round 1."""
    body: dict[str, Any] = {
        "processes": [
            {
                "process_id": "sensor-a",
                "segments": [
                    segment([1.0, 2.0, 3.0], [1.5, 3.0, 4.5]),
                    segment([4.0, 5.0], [6.0, 7.5]),
                ],
            },
            {
                "process_id": "sensor-b",
                "segments": [
                    segment([1.0, 2.0], [1.4, 2.9]),
                ],
            },
        ],
        "parameters": {"slope": 1.0, "intercept": 0.0},
        "momentum": {"slope": 0.0, "intercept": 0.0},
        "step": 7,
        "scale": 1.0,
        "learning_rate": 0.01,
        "momentum_coefficient": 0.9,
    }
    body.update(overrides)
    return body


def overflowing_request(**overrides: Any) -> dict[str, Any]:
    """One side overflows at ``scale=4`` but not at the halved retry scale ``2``.

    With slope=1, intercept=0 and a single point (100, 0) the slope gradient is
    exactly 20000.  Scaled by 4 it is 80000 -> FP16 ``inf``; scaled by 2 it is
    40000 -> an exact FP16 value.  The other side is a no-op gradient.
    """
    body = base_request(
        processes=[
            {
                "process_id": "sensor-a",
                "segments": [
                    segment([100.0], [0.0]),
                ],
            },
            {
                "process_id": "sensor-b",
                "segments": [
                    segment([1.0, 2.0], [1.0, 2.0]),
                ],
            },
        ],
        scale=4.0,
    )
    body.update(overrides)
    return body


def deep_copy(body: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(body)
