from typing import Any, Dict, Optional, Union

import logging
import os
import time
import uuid

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from .config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from .metrics import record_request, get_metrics_snapshot
from .drift import OnlineProfile, compare_profiles, load_profile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("serve")

app = FastAPI()

MODEL_PATH = os.path.join("models", "lr_pipeline.joblib")
BASELINE_PROFILE_PATH = os.path.join("reports", "profile_baseline.json")
model = None
online_profile = None


@app.on_event("startup")
def load_model():
    global model, online_profile
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Train LR first.")
    model = joblib.load(MODEL_PATH)
    if os.path.exists(BASELINE_PROFILE_PATH):
        baseline = load_profile(BASELINE_PROFILE_PATH)
        online_profile = OnlineProfile(baseline)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return pd.isna(value)


def build_input_df(features: Dict[str, Optional[Union[int, float, str]]]) -> (pd.DataFrame, int):
    row: Dict[str, Any] = {}
    missing_fields = 0

    for col in NUMERICAL_FEATURES:
        row[col] = np.nan
    for col in CATEGORICAL_FEATURES:
        row[col] = None

    for col in NUMERICAL_FEATURES:
        value = features.get(col, None)
        if _is_missing(value):
            missing_fields += 1
            row[col] = np.nan
        else:
            try:
                row[col] = float(value)
            except (TypeError, ValueError):
                missing_fields += 1
                row[col] = np.nan

    for col in CATEGORICAL_FEATURES:
        value = features.get(col, None)
        if _is_missing(value):
            missing_fields += 1
            row[col] = None
        else:
            row[col] = value

    df = pd.DataFrame([row], columns=NUMERICAL_FEATURES + CATEGORICAL_FEATURES)
    return df, missing_fields


def build_input_df_batch(items: list) -> (pd.DataFrame, int):
    rows = []
    missing_total = 0
    for features in items:
        df, missing = build_input_df(features)
        rows.append(df)
        missing_total += missing
    if rows:
        batch_df = pd.concat(rows, ignore_index=True)
    else:
        batch_df = pd.DataFrame(columns=NUMERICAL_FEATURES + CATEGORICAL_FEATURES)
    return batch_df, missing_total


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/metrics")
def metrics():
    return get_metrics_snapshot(MODEL_PATH)


@app.get("/drift_report")
def drift_report():
    if not os.path.exists(BASELINE_PROFILE_PATH):
        raise HTTPException(status_code=404, detail="baseline profile not found")
    if online_profile is None:
        return {"status": "insufficient data", "samples": 0}
    if online_profile.total_samples < 200:
        return {"status": "insufficient data", "samples": online_profile.total_samples}

    baseline = load_profile(BASELINE_PROFILE_PATH)
    current = online_profile.snapshot()
    report = compare_profiles(baseline, current)

    numeric_sorted = sorted(
        report.get("numeric", {}).items(),
        key=lambda x: x[1].get("psi", 0.0),
        reverse=True,
    )
    report["numeric_sorted"] = [
        {"feature": name, **stats} for name, stats in numeric_sorted
    ]
    report["samples"] = online_profile.total_samples
    return report


@app.post("/predict")
def predict(payload: Dict[str, Any], request: Request, response: Response):
    start_time = time.perf_counter()
    total_fields = len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES)
    missing_fields = total_fields
    ok = False

    request_id = getattr(request.state, "request_id", "unknown")

    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        features = payload.get("features", payload)
        if not isinstance(features, dict):
            raise HTTPException(status_code=400, detail="Request body must be a feature dict")

        input_df, missing_fields = build_input_df(features)
        if online_profile is not None:
            online_profile.update(features)
        proba = model.predict_proba(input_df)[:, 1]
        ok = True
        return {"p_click": float(proba[0])}
    except HTTPException as exc:
        logger.warning("request_id=%s error=%s", request_id, exc.detail)
        raise exc
    except Exception as exc:
        logger.exception("request_id=%s unexpected_error=%s", request_id, exc)
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        record_request(latency_ms, missing_fields, ok, endpoint="predict")
        missing_rate = missing_fields / total_fields if total_fields else 0.0
        logger.info(
            "request_id=%s latency_ms=%.2f missing_fields=%d missing_rate=%.4f ok=%s",
            request_id,
            latency_ms,
            missing_fields,
            missing_rate,
            ok,
        )


@app.post("/predict_batch")
def predict_batch(payload: Dict[str, Any], request: Request, response: Response):
    start_time = time.perf_counter()
    ok = False
    request_id = getattr(request.state, "request_id", "unknown")

    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        items = payload.get("items")
        if not isinstance(items, list):
            raise HTTPException(status_code=400, detail="Request body must include 'items' list")
        if len(items) == 0:
            raise HTTPException(status_code=400, detail="items must be non-empty")
        if len(items) > 500:
            raise HTTPException(status_code=413, detail="batch size exceeds 500")

        batch_df, missing_total = build_input_df_batch(items)
        if online_profile is not None:
            for features in items:
                if isinstance(features, dict):
                    online_profile.update(features)

        proba = model.predict_proba(batch_df)[:, 1]
        ok = True
        return {"p_click": [float(x) for x in proba]}
    except HTTPException as exc:
        logger.warning("request_id=%s error=%s", request_id, exc.detail)
        raise exc
    except Exception as exc:
        logger.exception("request_id=%s unexpected_error=%s", request_id, exc)
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        missing_avg = 0
        if "items" in payload and isinstance(payload.get("items"), list) and payload["items"]:
            missing_avg = int(missing_total / len(payload["items"]))
        record_request(latency_ms, missing_avg, ok, endpoint="predict_batch")
        logger.info(
            "request_id=%s latency_ms=%.2f batch_size=%s missing_avg=%d ok=%s",
            request_id,
            latency_ms,
            len(payload.get("items", [])) if isinstance(payload.get("items"), list) else "n/a",
            missing_avg,
            ok,
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.serve:app", host="localhost", port=8000)
