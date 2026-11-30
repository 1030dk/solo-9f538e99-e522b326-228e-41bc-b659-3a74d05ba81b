"""Command-line rehearsal: clean step, single-side overflow + retry, budget stop,
intra-segment FP32 overflow recovery, and an unscaled gradient outside FP32.

Usage:
    python examples/rehearsal.py --base-url http://127.0.0.1:8000
    python examples/rehearsal.py            # in-process TestClient, no server

Must run under a ``__main__`` guard: the server spawns worker processes, and
this script itself is harmless either way, but the guard keeps the example
copy-pasteable into any spawn-based launcher.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def clean_body() -> dict:
    return {
        "processes": [
            {
                "process_id": "sensor-a",
                "segments": [
                    {"readings": [1.0, 2.0, 3.0, 4.0], "calibrations": [2.1, 4.2, 5.9, 8.1]},
                    {"readings": [5.0, 6.0], "calibrations": [10.2, 11.8]},
                ],
            },
            {
                "process_id": "sensor-b",
                "segments": [
                    {"readings": [1.5, 2.5, 3.5], "calibrations": [3.0, 5.1, 6.8]},
                ],
            },
        ],
        "parameters": {"slope": 1.0, "intercept": 0.0},
        "momentum": {"slope": 0.1, "intercept": -0.05},
        "step": 12,
        "scale": 8.0,
    }


def overflow_body() -> dict:
    """sensor-a overflows at scale 8 but fits at the halved retry scale 4.

    One point (x=100, y=50) with slope=1, intercept=0 gives a slope gradient of
    2 * (100 - 50) * 100 = 10000: 80000 scaled by 8 (overflow), 40000 scaled by
    4 (finite).  sensor-b stays finite, which demonstrates that both sides
    discard round 1 anyway.
    """
    body = clean_body()
    body["processes"] = [
        {"process_id": "sensor-a", "segments": [{"readings": [100.0], "calibrations": [50.0]}]},
        {"process_id": "sensor-b", "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}]},
    ]
    body["parameters"] = {"slope": 1.0, "intercept": 0.0}
    body["scale"] = 8.0
    return body


def budget_body() -> dict:
    """Same overflow, but no budget to reuse or recompute anything."""
    body = overflow_body()
    body["retry_limits"] = {"reuse_segment_limit": 0, "recompute_point_limit": 0}
    return body


def cancellation_body() -> dict:
    """sensor-a's FP32 products overflow, but the residuals cancel to zero.

    Without recovery this round would look like an FP16 overflow (``nan``) and
    need a retry; with recovery the gradient is exactly zero and round 1
    applies even under zero retry budget.
    """
    body = clean_body()
    body["processes"] = [
        {
            "process_id": "sensor-a",
            "segments": [{"readings": [1e20, 1e20], "calibrations": [0.0, 2e20]}],
        },
        {
            "process_id": "sensor-b",
            "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}],
        },
    ]
    body["parameters"] = {"slope": 1.0, "intercept": 0.0}
    body["momentum"] = {"slope": 0.0, "intercept": 0.0}
    body["scale"] = 8.0
    body["retry_limits"] = {"reuse_segment_limit": 0, "recompute_point_limit": 0}
    return body


def fp32_overflow_body() -> dict:
    """A segment whose true unscaled slope gradient (~2e40) exceeds FP32."""
    body = clean_body()
    body["processes"] = [
        {
            "process_id": "sensor-a",
            "segments": [{"readings": [1e20], "calibrations": [0.0]}],
        },
        {
            "process_id": "sensor-b",
            "segments": [{"readings": [1.0, 2.0], "calibrations": [1.0, 2.0]}],
        },
    ]
    body["parameters"] = {"slope": 1.0, "intercept": 0.0}
    body["scale"] = 8.0
    return body


def post(base_url: str | None, body: dict) -> dict:
    if base_url:
        import urllib.request

        request = urllib.request.Request(
            base_url.rstrip("/") + "/train",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    from fastapi.testclient import TestClient

    from app.main import app

    response = TestClient(app).post("/train", json=body)
    response.raise_for_status()
    return response.json()


def summarize(name: str, result: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"status={result['status']} step={result['step']} restored={result['state_restored']}")
    if result.get("fp32_overflow"):
        print(f"  fp32_overflow={result['fp32_overflow']}")
    for round_report in result["rounds"]:
        print(
            f"  round {round_report['round']}: outcome={round_report['outcome']} "
            f"scale={round_report['scale']} overflow={round_report['overflow_processes']}"
        )
        for process in round_report["processes"]:
            print(
                f"    {process['process_id']} pid={process['worker_pid']} "
                f"overflow={process['overflowed']} components={process['overflow_components']} "
                f"recovered={process['recovered_segments']} "
                f"fp32_overflow={process['fp32_overflow']} "
                f"reused={process['reused_segments']} recomputed={process['recomputed_segments']}"
            )
    retained = result["retention"]
    print(
        f"  retained: reused={retained['reused_segments']} "
        f"recomputed={retained['recomputed_segments']} "
        f"recomputed_points={retained['recomputed_points']}"
    )
    print(
        "  parameters="
        f"{result['parameters']} momentum={result['momentum']} "
        f"gradient={result['gradient']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None, help="Running server; omit for in-process")
    parser.add_argument("--json", action="store_true", help="Print raw JSON too")
    args = parser.parse_args()

    for name, body in (
        ("clean step", clean_body()),
        ("single-side overflow with retry", overflow_body()),
        ("retry budget exceeded", budget_body()),
        ("intra-segment FP32 overflow recovered to zero", cancellation_body()),
        ("unscaled gradient outside FP32", fp32_overflow_body()),
    ):
        result = post(args.base_url, body)
        summarize(name, result)
        if args.json:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
