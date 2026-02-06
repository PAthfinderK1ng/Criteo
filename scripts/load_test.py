import argparse
import asyncio
import os
import random
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import httpx

from src.config import ALL_COLUMNS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def build_payload_from_row(row: pd.Series) -> Dict[str, object]:
    features = {}
    for col in NUMERICAL_FEATURES + CATEGORICAL_FEATURES:
        value = row.get(col, None)
        if pd.isna(value):
            value = None
        features[col] = value
    return features


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


async def _send_single(client: httpx.AsyncClient, url: str, payload: Dict[str, object]) -> Tuple[float, bool]:
    t0 = time.perf_counter()
    ok = True
    try:
        resp = await client.post(url, json=payload, timeout=10)
        resp.raise_for_status()
    except Exception:
        ok = False
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return latency_ms, ok


async def _send_batch(client: httpx.AsyncClient, url: str, items: List[Dict[str, object]]) -> Tuple[float, bool]:
    t0 = time.perf_counter()
    ok = True
    try:
        resp = await client.post(url, json={"items": items}, timeout=20)
        resp.raise_for_status()
    except Exception:
        ok = False
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return latency_ms, ok


def _make_payloads(df: pd.DataFrame) -> List[Dict[str, object]]:
    payloads = []
    for _, row in df.iterrows():
        payloads.append(build_payload_from_row(row))
    return payloads


def main():
    parser = argparse.ArgumentParser(description="Simple load test for CTR service")
    parser.add_argument("--n", type=int, default=200, help="Number of requests (or batches)")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000/predict", help="Predict endpoint URL")
    parser.add_argument("--data", type=str, default="data/raw/Criteo_1M_with_nans.csv", help="Path to raw data CSV")
    parser.add_argument("--sample", type=int, default=50000, help="Number of rows to sample for request pool")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent tasks")
    parser.add_argument("--mode", type=str, choices=["single", "batch"], default="single")
    parser.add_argument("--batch_size", type=int, default=50, help="Batch size for batch mode")
    parser.add_argument("--cold", type=int, default=0, help="Run a cold-start request")

    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data file not found: {args.data}")

    df = pd.read_csv(
        args.data,
        header=None,
        names=ALL_COLUMNS,
        nrows=args.sample,
        low_memory=False,
    )

    if len(df) == 0:
        raise RuntimeError("No data loaded for sampling")

    print(f"Loaded {len(df)} rows for sampling requests.")

    payload_pool = _make_payloads(df)
    latencies: List[float] = []
    errors = 0
    cold_latency = None

    async def worker(client: httpx.AsyncClient, task_count: int):
        nonlocal errors
        for _ in range(task_count):
            if args.mode == "single":
                payload = random.choice(payload_pool)
                latency_ms, ok = await _send_single(client, args.url, payload)
            else:
                items = random.sample(payload_pool, min(args.batch_size, len(payload_pool)))
                latency_ms, ok = await _send_batch(client, args.url, items)
            latencies.append(latency_ms)
            if not ok:
                errors += 1

    async def run_all():
        nonlocal cold_latency
        async with httpx.AsyncClient() as client:
            if args.cold == 1:
                if args.mode == "single":
                    payload = random.choice(payload_pool)
                    cold_latency, ok = await _send_single(client, args.url, payload)
                else:
                    items = random.sample(payload_pool, min(args.batch_size, len(payload_pool)))
                    cold_latency, ok = await _send_batch(client, args.url, items)
                if not ok:
                    errors += 1

            per_worker = args.n // args.concurrency
            remainder = args.n % args.concurrency
            tasks = []
            for i in range(args.concurrency):
                count = per_worker + (1 if i < remainder else 0)
                if count > 0:
                    tasks.append(worker(client, count))
            await asyncio.gather(*tasks)

    start_time = time.time()
    asyncio.run(run_all())
    total_time = time.time() - start_time

    qps = args.n / total_time if total_time > 0 else 0.0
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    error_rate = errors / args.n if args.n else 0.0

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = f"""\n## {now} | mode={args.mode}, concurrency={args.concurrency}, batch_size={args.batch_size}\n"""
    section += f"- Total Requests: {args.n}\n"
    section += f"- Errors: {errors} (error_rate={error_rate:.2%})\n"
    section += f"- Avg Latency (ms): {avg_latency:.2f}\n"
    section += f"- P50 Latency (ms): {p50:.2f}\n"
    section += f"- P95 Latency (ms): {p95:.2f}\n"
    section += f"- QPS: {qps:.2f}\n"
    if cold_latency is not None:
        section += f"- Cold Start Latency (ms): {cold_latency:.2f}\n"

    os.makedirs("reports", exist_ok=True)
    report_path = os.path.join("reports", "latency.md")
    if not os.path.exists(report_path):
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Load Test Report\n")

    with open(report_path, "a", encoding="utf-8") as f:
        f.write(section)

    print(section)
    print(f"Appended report to {report_path}")


if __name__ == "__main__":
    main()
