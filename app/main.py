"""FastAPI application exposing the mixed-precision calibration drill."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .mathcore import FP16_MAX
from .schemas import HealthResponse, RetryLimits, TrainingRequest, TrainingResult
from .training import (
    DEFAULT_RECOMPUTE_POINT_LIMIT,
    DEFAULT_REUSE_SEGMENT_LIMIT,
    run_drill,
)
from .worker import WorkerFailure

app = FastAPI(
    title="Dual-Process Calibration Drill",
    version="1.0.0",
    description=(
        "Mixed-precision (FP32 compute, FP16 transport) training-step drill for "
        "two sensor calibration processes. Submit exactly two sample groups via "
        "POST /train; results report per-round overflow, retry budgets, and the "
        "samples actually retained."
    ),
)


def limits_from_env() -> RetryLimits:
    """Server-side retry budgets, overridable through environment variables."""
    return RetryLimits(
        reuse_segment_limit=int(
            os.environ.get(
                "CALIBRATION_REUSE_SEGMENT_LIMIT", DEFAULT_REUSE_SEGMENT_LIMIT
            )
        ),
        recompute_point_limit=int(
            os.environ.get(
                "CALIBRATION_RECOMPUTE_POINT_LIMIT", DEFAULT_RECOMPUTE_POINT_LIMIT
            )
        ),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        fp16_max=FP16_MAX,
        retry_limits=limits_from_env(),
    )


@app.post(
    "/train",
    response_model=TrainingResult,
    summary="Run one synchronized mixed-precision training step",
)
def train(request: TrainingRequest) -> TrainingResult:
    try:
        return run_drill(request, limits_from_env())
    except WorkerFailure as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return _INDEX_HTML


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Calibration drill</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 46rem; margin: 2rem auto;">
  <h1>Dual-process calibration drill</h1>
  <p>POST a JSON body with exactly two <code>processes</code> (sample groups), each
  holding equal-length <code>readings</code> and <code>calibrations</code> per
  segment, plus the current <code>parameters</code>, <code>momentum</code>,
  <code>step</code>, and loss <code>scale</code>.</p>
  <p>Interactive docs: <a href="/docs">/docs</a> · Health: <a href="/health">/health</a></p>
</body>
</html>
"""
