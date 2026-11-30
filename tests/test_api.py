"""End-to-end API tests for the two-process calibration drill.

These exercise real child processes (spawned via the app's worker module), so
they also verify the FastAPI + multiprocessing integration.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.mathcore import linear_mse_gradient
from tests.conftest import base_request, overflowing_request

MAX_REUSE = 4
MAX_RECOMPUTE_POINTS = 64


def _expected_gradient(body: dict) -> np.ndarray:
    """Independent reference: compute each segment gradient, unscale, average."""
    params = [body["parameters"]["slope"], body["parameters"]["intercept"]]
    gradients, sizes = [], []
    for group in body["processes"]:
        for segment in group["segments"]:
            g = linear_mse_gradient(
                np.array(segment["readings"], dtype=np.float32),
                np.array(segment["calibrations"], dtype=np.float32),
                params[0],
                params[1],
            )
            gradients.append(g)
            sizes.append(len(segment["readings"]))
    total = sum(g.astype(np.float64) * n for g, n in zip(gradients, sizes))
    return total / sum(sizes)


def test_docs_and_health(client) -> None:
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "swagger-ui" in docs.text.lower()

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["retry_limits"]["reuse_segment_limit"] == MAX_REUSE
    assert health["retry_limits"]["recompute_point_limit"] == MAX_RECOMPUTE_POINTS


def test_clean_round_updates_once(client) -> None:
    body = base_request()
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "updated"
    assert data["step"] == body["step"] + 1
    assert data["state_restored"] is False
    assert data["applied_round"] == 1
    assert len(data["rounds"]) == 1
    assert data["rounds"][0]["outcome"] == "applied"
    assert data["rounds"][0]["overflow_processes"] == []

    # Two distinct worker processes actually did the FP32 work.
    pids = {p["worker_pid"] for p in data["rounds"][0]["processes"]}
    assert len(pids) == 2

    # One momentum update from the unscaled, sample-averaged gradient.
    expected = _expected_gradient(body)
    applied = np.array(
        [data["gradient"]["slope"], data["gradient"]["intercept"]], dtype=np.float64
    )
    assert np.allclose(applied, expected, rtol=0, atol=1e-3)

    velocity = 0.9 * np.array(
        [body["momentum"]["slope"], body["momentum"]["intercept"]]
    ) + applied
    expected_params = np.array(
        [body["parameters"]["slope"], body["parameters"]["intercept"]]
    ) - 0.01 * velocity
    assert np.allclose(
        [data["parameters"]["slope"], data["parameters"]["intercept"]],
        expected_params,
        atol=1e-9,
    )
    assert np.allclose(
        [data["momentum"]["slope"], data["momentum"]["intercept"]], velocity
    )

    # Retention lists the samples that produced the update.
    assert data["retention"]["recomputed_segments"] == 3
    assert data["retention"]["reused_segments"] == 0
    assert data["retention"]["recomputed_points"] == 7


def test_single_side_overflow_retries_at_half_scale(client) -> None:
    body = overflowing_request()
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "updated_after_retry"
    assert data["step"] == body["step"] + 1
    assert data["state_restored"] is False
    assert len(data["rounds"]) == 2

    first, second = data["rounds"]
    # Round 1 overflows only on sensor-a, but the round is discarded wholesale.
    assert first["outcome"] == "discarded_overflow"
    assert first["discarded"] is True
    assert first["overflow_processes"] == ["sensor-a"]
    assert first["scale"] == 4.0
    by_id = {p["process_id"]: p for p in first["processes"]}
    assert by_id["sensor-a"]["overflowed"] is True
    assert by_id["sensor-a"]["overflow_components"] == ["slope"]
    assert by_id["sensor-b"]["overflowed"] is False

    # Round 2 reruns with scale/2 and applies.
    assert second["outcome"] == "applied"
    assert second["scale"] == 2.0
    assert second["overflow_processes"] == []
    assert second["planned"]["within_budgets"] is True


def test_retry_reuses_unscaled_gradients_within_budget(client) -> None:
    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 1, "recompute_point_limit": 2}
    )
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    second = data["rounds"][1]

    # Greedy by points: the 2-point sensor-b segment is cached and reused.
    assert len(second["planned"]["reused"]) == 1
    assert second["planned"]["reused"][0]["mode"] == "reused"
    assert second["planned"]["reused"][0]["process_id"] == "sensor-b"
    assert second["planned"]["recomputed_points"] == 1
    reused_process = next(p for p in second["processes"] if p["reused_segments"])
    assert reused_process["process_id"] == "sensor-b"
    assert reused_process["reused_segments"] == [0]

    assert data["retention"]["reused_segments"] == 1
    assert data["retention"]["recomputed_segments"] == 1
    assert data["retention"]["recomputed_points"] == 1


def test_retry_must_run_when_budget_allows(client) -> None:
    # The point budget alone could cover recomputation, but only by ignoring
    # the reuse limit.  The spec says a retry that fits must be completed.
    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 0, "recompute_point_limit": 3}
    )
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "updated_after_retry"
    assert data["step"] == body["step"] + 1
    second = data["rounds"][1]
    assert second["executed"] is True
    assert second["planned"]["recomputed_points"] == 3
    assert second["planned"]["within_budgets"] is True
    # Zero reuse was allowed, so everything was recomputed.
    assert second["planned"]["reused"] == []
    assert data["retention"]["recomputed_points"] == 3

    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 2, "recompute_point_limit": 0}
    )
    data = client.post("/train", json=body).json()
    assert data["status"] == "updated_after_retry"
    assert data["retention"]["reused_segments"] == 2
    assert data["retention"]["recomputed_segments"] == 0
    assert data["retention"]["recomputed_points"] == 0

def test_retry_budget_exceeded_restores_state(client) -> None:
    body = overflowing_request(
        retry_limits={"reuse_segment_limit": 0, "recompute_point_limit": 0}
    )
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "rolled_back_retry_budget"
    assert data["step"] == body["step"]
    assert data["state_restored"] is True
    assert data["applied_round"] is None
    assert data["gradient"] is None
    assert data["parameters"] == body["parameters"]
    assert data["momentum"] == body["momentum"]

    assert len(data["rounds"]) == 2
    skipped = data["rounds"][1]
    assert skipped["executed"] is False
    assert skipped["outcome"] == "skipped_budget"
    assert skipped["planned"]["within_budgets"] is False
    assert skipped["planned"]["recomputed_points"] == 3

    # Nothing retained because the original state is what is returned.
    assert data["retention"]["reused_segments"] == 0
    assert data["retention"]["recomputed_segments"] == 0


def test_retry_still_overflowing_restores_state(client) -> None:
    # At scale 4 the slope gradient 20000 -> 80000 overflows.  At the retry
    # scale 2 it is 40000, which is still finite, so use a larger scale so the
    # halved scale also overflows: need 2*grad > 65504 -> grad > 32752.
    body = base_request(
        processes=[
            {
                "process_id": "sensor-a",
                "segments": [{"readings": [100.0], "calibrations": [0.0]}],
            },
            {
                "process_id": "sensor-b",
                "segments": [{"readings": [1.0], "calibrations": [1.0]}],
            },
        ],
        parameters={"slope": 1.0, "intercept": 0.0},
        scale=8.0,
    )
    # gradient = 2 * (1*100 + 0 - 0) * 100 = 20000 -> 160000 at scale 8,
    # 80000 at the retry scale 4; both exceed the FP16 maximum.
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "rolled_back_overflow"
    assert data["state_restored"] is True
    assert data["step"] == body["step"]
    assert data["parameters"] == body["parameters"]
    assert data["momentum"] == body["momentum"]
    assert data["rounds"][0]["overflow_processes"] == ["sensor-a"]
    assert data["rounds"][1]["overflow_processes"] == ["sensor-a"]
    assert data["rounds"][1]["outcome"] == "rolled_back_overflow"
    # The retry did reuse the cached unscaled gradient (allowed by budget),
    # but the state was restored, so nothing is reported as retained.
    assert data["rounds"][1]["planned"]["reused"]
    assert data["rounds"][1]["processes"][0]["reused_segments"] == [0]
    assert data["retention"]["reused_segments"] == 0
    assert data["retention"]["recomputed_segments"] == 0


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda b: b["processes"][0]["segments"][0]["calibrations"].pop(), "equal length"),
        (lambda b: b["processes"].pop(), "at least 2"),
        (lambda b: b["processes"][1].update(process_id="sensor-a"), "distinct"),
        (lambda b: b.update(scale=0), "scale"),
        (
            lambda b: b["processes"][0]["segments"][0].update(
                readings=[1e39], calibrations=[1e39]
            ),
            "float32",
        ),
        (lambda b: b.update(step=-1), "greater than or equal to 0"),
    ],
)
def test_invalid_requests_are_rejected(client, mutate, needle) -> None:
    body = base_request()
    mutate(body)
    response = client.post("/train", json=body)
    assert response.status_code == 422, response.text
    assert needle.lower() in json.dumps(response.json()).lower()


def test_extra_fields_are_rejected(client) -> None:
    body = base_request()
    body["unexpected"] = True
    response = client.post("/train", json=body)
    assert response.status_code == 422
