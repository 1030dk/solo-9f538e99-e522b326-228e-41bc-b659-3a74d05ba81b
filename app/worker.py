"""The two training worker processes and their parent-side handle.

A drill request spawns exactly two OS processes (one per sample group).  Both
stay alive for the whole request, so the optional retry round runs in the same
two processes as the first round.  Each worker computes FP32 gradients with
NumPy and performs the loss-scaled FP16 cast; overflow is decided from the
resulting float16 values.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any, Sequence

import numpy as np

from .mathcore import (
    data_to_fp32_vector,
    has_overflow,
    linear_mse_gradient,
    overflow_components,
    scale_to_fp16,
)

START_METHOD = os.environ.get("CALIBRATION_MP_START", "spawn")
ROUND_TIMEOUT_SECONDS = float(os.environ.get("CALIBRATION_ROUND_TIMEOUT", "30"))


def compute_segment(
    readings: np.ndarray,
    calibrations: np.ndarray,
    parameters: Sequence[float],
    scale: float,
) -> dict[str, Any]:
    """FP32 gradient for one segment plus its scaled FP16 cast."""
    gradient = linear_mse_gradient(
        readings, calibrations, float(parameters[0]), float(parameters[1])
    )
    scaled_fp16, _ = scale_to_fp16(gradient, scale)
    return {
        "gradient_fp32": [float(v) for v in gradient],
        "scaled_fp16": [float(v) for v in scaled_fp16],
        "overflow": has_overflow(scaled_fp16),
        "overflow_components": overflow_components(scaled_fp16),
    }


def compute_round(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute one process group's segments for one round.

    ``payload["reuse"]`` maps ``segment_index`` to a previously computed FP32
    gradient; those segments skip the linear regression and only redo the loss
    scaling and FP16 cast.
    """
    process_id = payload["process_id"]
    parameters = payload["parameters"]
    scale = float(payload["scale"])
    reuse: dict[str, list[float]] = payload.get("reuse", {})

    segments_out: list[dict[str, Any]] = []
    for segment in payload["segments"]:
        index = int(segment["index"])
        readings = data_to_fp32_vector(segment["readings"], field="readings")
        calibrations = data_to_fp32_vector(
            segment["calibrations"], field="calibrations"
        )
        if str(index) in reuse:
            gradient = np.asarray(reuse[str(index)], dtype=np.float32)
            scaled_fp16, _ = scale_to_fp16(gradient, scale)
            result = {
                "gradient_fp32": [float(v) for v in gradient],
                "scaled_fp16": [float(v) for v in scaled_fp16],
                "overflow": has_overflow(scaled_fp16),
                "overflow_components": overflow_components(scaled_fp16),
            }
            mode = "reused"
        else:
            result = compute_segment(readings, calibrations, parameters, scale)
            mode = "recomputed"
        result.update(
            {
                "process_id": process_id,
                "segment_index": index,
                "points": int(readings.size),
                "mode": mode,
            }
        )
        segments_out.append(result)

    return {
        "process_id": process_id,
        "worker_pid": os.getpid(),
        "scale": scale,
        "segments": segments_out,
        "overflow": any(segment["overflow"] for segment in segments_out),
        "overflow_components": sorted(
            {
                component
                for segment in segments_out
                for component in segment["overflow_components"]
            }
        ),
    }


def _worker_loop(conn: Any) -> None:
    """Child process: serve round commands until the parent closes the pipe."""
    while True:
        try:
            message = conn.recv()
        except EOFError:
            break
        if message is None:
            break
        try:
            reply = {"ok": True, "result": compute_round(message)}
        except BaseException as exc:  # keep the parent informed, never hang
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        conn.send(reply)
    conn.close()


class WorkerFailure(RuntimeError):
    """A worker process failed or timed out during a round."""


class DualProcessGroup:
    """Two long-lived worker processes, one per sample group.

    Usage::

        with DualProcessGroup(["a", "b"]) as group:
            results = group.run_round([payload_a, payload_b])
    """

    def __init__(self, process_ids: Sequence[str]) -> None:
        if len(process_ids) != 2:
            raise ValueError("the drill requires exactly two processes")
        self.process_ids = list(process_ids)
        self._ctx = mp.get_context(START_METHOD)
        self._procs: list[mp.Process] = []
        self._conns: list[Any] = []
        self._dead = False
        try:
            for process_id in self.process_ids:
                parent_conn, child_conn = self._ctx.Pipe(duplex=True)
                proc = self._ctx.Process(
                    target=_worker_loop,
                    args=(child_conn,),
                    name=f"calibration-worker-{process_id}",
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._procs.append(proc)
                self._conns.append(parent_conn)
        except BaseException:
            # Do not leak a half-started worker group.
            self.close()
            raise

    # -- round execution ---------------------------------------------------
    def _send_all(self, payloads: Sequence[dict[str, Any]]) -> None:
        for conn, payload in zip(self._conns, payloads):
            conn.send(payload)

    def _recv_all(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for conn, proc in zip(self._conns, self._procs):
            if not conn.poll(ROUND_TIMEOUT_SECONDS):
                self._dead = True
                raise WorkerFailure(
                    f"worker {proc.name} did not answer within "
                    f"{ROUND_TIMEOUT_SECONDS:g}s"
                )
            try:
                reply = conn.recv()
            except (EOFError, OSError) as exc:
                self._dead = True
                raise WorkerFailure(
                    f"worker {proc.name} exited before replying ({exc})"
                ) from exc
            if not reply.get("ok"):
                self._dead = True
                raise WorkerFailure(f"worker {proc.name} failed: {reply['error']}")
            results.append(reply["result"])
        return results

    def run_round(self, payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Send one round to both workers, wait for both reports."""
        if self._dead:
            raise WorkerFailure("worker group is no longer usable")
        if len(payloads) != 2:
            raise ValueError("a round needs exactly two payloads")
        if any(not proc.is_alive() for proc in self._procs):
            self._dead = True
            raise WorkerFailure("a worker process exited unexpectedly")
        self._send_all(payloads)
        return self._recv_all()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(None)
            except (OSError, ValueError):
                pass
        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=ROUND_TIMEOUT_SECONDS)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        self._procs.clear()
        self._conns.clear()

    def __enter__(self) -> "DualProcessGroup":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
