from collections import deque
from threading import Lock
import os
import numpy as np


_MAX_HISTORY = 2000

_state = {
    "total_requests": 0,
    "total_errors": 0,
    "latency_ms": deque(maxlen=_MAX_HISTORY),
    "missing_fields": deque(maxlen=_MAX_HISTORY),
    "endpoints": {},
}

_lock = Lock()


def _get_endpoint_state(endpoint: str) -> dict:
    endpoints = _state["endpoints"]
    if endpoint not in endpoints:
        endpoints[endpoint] = {
            "total_requests": 0,
            "total_errors": 0,
            "latency_ms": deque(maxlen=_MAX_HISTORY),
            "missing_fields": deque(maxlen=_MAX_HISTORY),
        }
    return endpoints[endpoint]


def record_request(latency_ms: float, missing_fields: int, ok: bool, endpoint: str = "predict") -> None:
    with _lock:
        _state["total_requests"] += 1
        if not ok:
            _state["total_errors"] += 1
        _state["latency_ms"].append(float(latency_ms))
        _state["missing_fields"].append(int(missing_fields))

        endpoint_state = _get_endpoint_state(endpoint)
        endpoint_state["total_requests"] += 1
        if not ok:
            endpoint_state["total_errors"] += 1
        endpoint_state["latency_ms"].append(float(latency_ms))
        endpoint_state["missing_fields"].append(int(missing_fields))


def _stats(values, percentiles=(50, 95)):
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.array(values, dtype=float)
    stats = {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
    }
    return stats


def _missing_stats(values):
    if not values:
        return {"mean": 0.0, "p95": 0.0}
    arr = np.array(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "p95": float(np.percentile(arr, 95)),
    }


def _get_model_version(model_path: str) -> str:
    env_version = os.getenv("MODEL_VERSION")
    if env_version:
        return env_version
    if os.path.exists(model_path):
        return f"mtime:{int(os.path.getmtime(model_path))}"
    return "unknown"


def _snapshot_endpoint_stats(endpoint_state: dict) -> dict:
    total_requests = endpoint_state["total_requests"]
    total_errors = endpoint_state["total_errors"]
    latency_values = list(endpoint_state["latency_ms"])
    missing_values = list(endpoint_state["missing_fields"])
    error_rate = (total_errors / total_requests) if total_requests else 0.0
    return {
        "total_requests": total_requests,
        "total_errors": total_errors,
        "error_rate": float(error_rate),
        "latency_ms": _stats(latency_values),
        "missing_fields": _missing_stats(missing_values),
    }


def get_metrics_snapshot(model_path: str = "models/lr_pipeline.joblib") -> dict:
    with _lock:
        total_requests = _state["total_requests"]
        total_errors = _state["total_errors"]
        latency_values = list(_state["latency_ms"])
        missing_values = list(_state["missing_fields"])

    error_rate = (total_errors / total_requests) if total_requests else 0.0

    endpoints_snapshot = {}
    with _lock:
        endpoints = dict(_state["endpoints"])

    for name, endpoint_state in endpoints.items():
        endpoints_snapshot[name] = _snapshot_endpoint_stats(endpoint_state)

    return {
        "total_requests": total_requests,
        "total_errors": total_errors,
        "error_rate": float(error_rate),
        "latency_ms": _stats(latency_values),
        "missing_fields": _missing_stats(missing_values),
        "model_version": _get_model_version(model_path),
        "endpoints": endpoints_snapshot,
    }
