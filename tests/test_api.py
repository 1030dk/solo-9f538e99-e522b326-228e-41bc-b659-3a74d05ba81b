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


# -- cancellation / FP32 intermediate overflow recovery ---------------------
def _single_cancel_segment_request(**overrides):
    """sensor-a: products overflow FP32, but the two residuals cancel to zero."""
    return base_request(
        processes=[
            {
                "process_id": "sensor-a",
                "segments": [
                    {
                        "readings": [1e20, 1e20],
                        "calibrations": [0.0, 2e20],
                    }
                ],
            },
            {
                "process_id": "sensor-b",
                "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}],
            },
        ],
        parameters={"slope": 1.0, "intercept": 0.0},
        scale=8.0,
    )


def _assert_reference_gradient_zero(body):
    # The independent reference must not go through the same overflowing FP32
    # path: recompute in float64 from the float32-converted inputs.
    params = [body["parameters"]["slope"], body["parameters"]["intercept"]]
    gradients, sizes = [], []
    for group in body["processes"]:
        for segment in group["segments"]:
            x = np.array(segment["readings"], dtype=np.float32).astype(np.float64)
            y = np.array(segment["calibrations"], dtype=np.float32).astype(np.float64)
            residual = np.float64(np.float32(params[0])) * x + np.float64(
                np.float32(params[1])
            ) - y
            gradients.append(
                np.array(
                    [2.0 / x.size * np.sum(residual * x), 2.0 / x.size * np.sum(residual)]
                )
            )
            sizes.append(x.size)
    total = sum(g * n for g, n in zip(gradients, sizes))
    reference = total / sum(sizes)
    assert np.allclose(reference, np.zeros(2), atol=0)
    return reference


def test_cancelling_segment_updates_in_round_one(client) -> None:
    # Before the fix this segment's FP32 reduction produced nan, the round was
    # treated as an FP16 overflow, and with no retry budget it rolled back.
    body = _single_cancel_segment_request(
        retry_limits={"reuse_segment_limit": 0, "recompute_point_limit": 0}
    )
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "updated"
    assert data["step"] == body["step"] + 1
    assert data["state_restored"] is False
    assert data["applied_round"] == 1
    assert data["gradient"] == {"slope": 0.0, "intercept": 0.0}
    assert _assert_reference_gradient_zero(body).tolist() == [0.0, 0.0]
    round_one = data["rounds"][0]
    assert round_one["outcome"] == "applied"
    assert round_one["overflow_processes"] == []
    by_id = {p["process_id"]: p for p in round_one["processes"]}
    assert by_id["sensor-a"]["recovered_segments"] == [0]
    assert by_id["sensor-a"]["fp32_overflow"] == []
    assert by_id["sensor-b"]["recovered_segments"] == []


def _recovered_overflow_request(**overrides):
    """sensor-a: products overflow FP32; recovered slope gradient is ~-1.76e33.

    At scale 6e-29 the recovered *unscaled* value is legitimately finite in
    FP32 but its scaled FP16 cast overflows; the halved retry scale 3e-29 fits.
    """
    body = base_request(
        processes=[
            {
                "process_id": "sensor-a",
                "segments": [
                    {
                        "readings": [1e20, 1e20],
                        "calibrations": [0.0, 2e20 + 2e13],
                    }
                ],
            },
            {
                "process_id": "sensor-b",
                "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}],
            },
        ],
        parameters={"slope": 1.0, "intercept": 0.0},
        scale=6e-29,
    )
    body.update(overrides)
    return body


def test_recovered_gradient_keeps_original_halving_retry(client) -> None:
    body = _recovered_overflow_request(
        retry_limits={"reuse_segment_limit": 1, "recompute_point_limit": 2}
    )
    data = client.post("/train", json=body).json()

    first, second = data["rounds"]
    assert first["outcome"] == "discarded_overflow"
    assert first["overflow_processes"] == ["sensor-a"]
    assert first["fp32_overflow"] == []
    by_id = {p["process_id"]: p for p in first["processes"]}
    assert by_id["sensor-a"]["recovered_segments"] == [0]
    # Round 2 scale is 3e-29, so the recovered slope ~-1.76e33 fits FP16.
    assert second["outcome"] == "applied"
    assert second["scale"] == pytest.approx(3e-29)
    assert second["planned"]["within_budgets"] is True
    # The retry reuses the recovered FP32 gradient within budget.
    assert second["processes"][0]["reused_segments"] == [0]
    # Reuse keeps the fact that the carried value was recovered in round 1.
    assert second["processes"][0]["recovered_segments"] == [0]

    assert data["status"] == "updated_after_retry"
    assert data["step"] == body["step"] + 1
    assert data["gradient"]["slope"] == pytest.approx(-8.796093e32, rel=0.5)
    assert data["fp32_overflow"] == []


def test_recovered_gradient_still_overflowing_fp16_rolls_back(client) -> None:
    body = _recovered_overflow_request(scale=1e-28)
    data = client.post("/train", json=body).json()

    assert data["status"] == "rolled_back_overflow"
    assert data["state_restored"] is True
    assert data["fp32_overflow"] == []
    assert data["rounds"][0]["outcome"] == "discarded_overflow"
    assert data["rounds"][1]["outcome"] == "rolled_back_overflow"


def test_recovered_gradient_recomputed_when_reuse_budget_is_zero(client) -> None:
    # The recovered segment must obey the retry budget like any other: with no
    # reuse allowed it is recomputed, recovered again, and still applies.
    body = _recovered_overflow_request(
        retry_limits={"reuse_segment_limit": 0, "recompute_point_limit": 4}
    )
    data = client.post("/train", json=body).json()

    assert data["status"] == "updated_after_retry"
    second = data["rounds"][1]
    assert second["outcome"] == "applied"
    assert second["planned"]["reused"] == []
    assert data["retention"]["recomputed_points"] == 4
    by_id = {p["process_id"]: p for p in second["processes"]}
    assert by_id["sensor-a"]["recovered_segments"] == [0]


def test_unscaled_gradient_beyond_fp32_rolls_back_immediately(client) -> None:
    # resid ~ 1e20 at x ~ 1e20, so the true slope gradient ~ 2e40 > FP32_MAX.
    # Halving the loss scale cannot help; the step must stop after round 1 and
    # report every offending process, segment and component.
    body = base_request(
        processes=[
            {
                "process_id": "sensor-a",
                "segments": [{"readings": [1e20], "calibrations": [0.0]}],
            },
            {
                "process_id": "sensor-b",
                "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}],
            },
        ],
        parameters={"slope": 1.0, "intercept": 0.0},
        momentum={"slope": 0.5, "intercept": -0.25},
        step=9,
        scale=8.0,
    )
    response = client.post("/train", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "rolled_back_fp32_overflow"
    assert data["state_restored"] is True
    assert data["step"] == body["step"]
    assert data["parameters"] == body["parameters"]
    assert data["momentum"] == body["momentum"]
    assert data["gradient"] is None
    assert data["applied_round"] is None
    assert data["retention"]["reused_segments"] == 0
    assert data["retention"]["recomputed_segments"] == 0

    # Exactly one round ran: no halving retry for a non-representable gradient.
    assert len(data["rounds"]) == 1
    round_one = data["rounds"][0]
    assert round_one["outcome"] == "rolled_back_fp32_overflow"
    assert round_one["fp32_overflow"] == [
        {
            "process_id": "sensor-a",
            "segment_index": 0,
            "components": ["slope"],
        }
    ]
    by_id = {p["process_id"]: p for p in round_one["processes"]}
    assert by_id["sensor-a"]["fp32_overflow"] == round_one["fp32_overflow"]
    assert by_id["sensor-b"]["fp32_overflow"] == []
    assert data["fp32_overflow"] == round_one["fp32_overflow"]


def test_fp32_overflow_reports_all_processes_and_components(client) -> None:
    # Two segments on different processes, each with both components out of
    # range, must all appear in the rollback list.
    body = base_request(
        processes=[
            {
                "process_id": "sensor-a",
                "segments": [{"readings": [1e20], "calibrations": [0.0]}],
            },
            {
                "process_id": "sensor-b",
                "segments": [
                    {"readings": [2e20], "calibrations": [0.0]},
                    {"readings": [1.0], "calibrations": [1.0]},
                ],
            },
        ],
        parameters={"slope": 1.0, "intercept": 2e38},
        step=3,
        scale=8.0,
    )
    data = client.post("/train", json=body).json()
    assert data["status"] == "rolled_back_fp32_overflow"
    reported = {
        (item["process_id"], item["segment_index"]): item["components"]
        for item in data["fp32_overflow"]
    }
    # sensor-b's second segment has y=1.0 with intercept=2e38, so it also
    # genuinely exceeds FP32 and must be listed too.
    assert reported == {
        ("sensor-a", 0): ["slope", "intercept"],
        ("sensor-b", 0): ["slope", "intercept"],
        ("sensor-b", 1): ["slope", "intercept"],
    }
    round_one = data["rounds"][0]
    by_id = {p["process_id"]: p for p in round_one["processes"]}
    assert by_id["sensor-b"]["fp32_overflow"] == [
        {
            "process_id": "sensor-b",
            "segment_index": 0,
            "components": ["slope", "intercept"],
        },
        {
            "process_id": "sensor-b",
            "segment_index": 1,
            "components": ["slope", "intercept"],
        },
    ]


def test_finite_segments_keep_original_result(client) -> None:
    body = base_request()
    data = client.post("/train", json=body).json()
    for process in data["rounds"][0]["processes"]:
        assert process["recovered_segments"] == []
        assert process["fp32_overflow"] == []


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
