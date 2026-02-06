import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import ALL_COLUMNS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


DEFAULT_BINS = 20
DEFAULT_TOPK = 10


def _safe_percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, q))


def _histogram(values: np.ndarray, bins: int) -> Tuple[List[float], List[float]]:
    if values.size == 0:
        return [0.0, 1.0], [1.0]
    hist, edges = np.histogram(values, bins=bins)
    total = hist.sum()
    pct = (hist / total).tolist() if total > 0 else [0.0] * len(hist)
    return edges.tolist(), pct


def _histogram_with_bins(values: np.ndarray, bins: List[float]) -> List[float]:
    if values.size == 0:
        return [1.0] * (len(bins) - 1)
    hist, _ = np.histogram(values, bins=bins)
    total = hist.sum()
    return (hist / total).tolist() if total > 0 else [0.0] * len(hist)


def build_profile(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str], topk: int = DEFAULT_TOPK) -> dict:
    profile = {"numeric": {}, "categorical": {}, "total_rows": int(len(df))}

    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        missing_rate = float(series.isna().mean())
        values = series.dropna().to_numpy(dtype=float)
        edges, pct = _histogram(values, DEFAULT_BINS)
        profile["numeric"][col] = {
            "missing_rate": missing_rate,
            "mean": float(np.mean(values)) if values.size else float("nan"),
            "var": float(np.var(values)) if values.size else float("nan"),
            "p5": _safe_percentile(values, 5),
            "p50": _safe_percentile(values, 50),
            "p95": _safe_percentile(values, 95),
            "hist": {"bins": edges, "pct": pct},
        }

    for col in categorical_cols:
        series = df[col]
        missing_rate = float(series.isna().mean())
        non_null = series.dropna().astype(str)
        if len(non_null) == 0:
            profile["categorical"][col] = {
                "missing_rate": missing_rate,
                "topk": [],
                "other_pct": 0.0,
            }
            continue

        counts = non_null.value_counts()
        total = counts.sum()
        topk_items = counts.head(topk)
        topk_list = [{"value": idx, "pct": float(val / total)} for idx, val in topk_items.items()]
        other_pct = float(1.0 - topk_items.sum() / total)
        profile["categorical"][col] = {
            "missing_rate": missing_rate,
            "topk": topk_list,
            "other_pct": max(other_pct, 0.0),
        }

    return profile


def psi_numeric(base_hist: List[float], new_hist: List[float]) -> float:
    eps = 1e-6
    if not base_hist or not new_hist:
        return 0.0
    base = np.array(base_hist, dtype=float) + eps
    new = np.array(new_hist, dtype=float) + eps
    base = base / base.sum()
    new = new / new.sum()
    return float(np.sum((new - base) * np.log(new / base)))


def compare_profiles(base: dict, new: dict) -> dict:
    report = {"numeric": {}, "categorical": {}}

    for col, base_stats in base.get("numeric", {}).items():
        new_stats = new.get("numeric", {}).get(col, {})
        base_missing = base_stats.get("missing_rate", 0.0)
        new_missing = new_stats.get("missing_rate", 0.0)
        base_hist = base_stats.get("hist", {}).get("pct", [])
        new_hist = new_stats.get("hist", {}).get("pct", [])
        report["numeric"][col] = {
            "missing_rate_diff": float(new_missing - base_missing),
            "psi": psi_numeric(base_hist, new_hist),
        }

    for col, base_stats in base.get("categorical", {}).items():
        new_stats = new.get("categorical", {}).get(col, {})
        base_missing = base_stats.get("missing_rate", 0.0)
        new_missing = new_stats.get("missing_rate", 0.0)
        base_topk = {item["value"] for item in base_stats.get("topk", [])}
        new_topk = {item["value"] for item in new_stats.get("topk", [])}
        union = base_topk.union(new_topk)
        overlap = len(base_topk.intersection(new_topk)) / len(union) if union else 1.0
        report["categorical"][col] = {
            "missing_rate_diff": float(new_missing - base_missing),
            "topk_overlap": float(overlap),
        }

    return report


class OnlineProfile:
    def __init__(self, baseline: dict):
        self.total_samples = 0
        self.numeric_bins = {}
        self.numeric_counts = {}
        self.numeric_missing = defaultdict(int)
        self.numeric_sum = defaultdict(float)
        self.numeric_sumsq = defaultdict(float)
        self.numeric_non_missing = defaultdict(int)

        for col, stats in baseline.get("numeric", {}).items():
            bins = stats.get("hist", {}).get("bins", [0.0, 1.0])
            self.numeric_bins[col] = bins
            self.numeric_counts[col] = [0] * (len(bins) - 1)

        self.categorical_topk = {}
        self.categorical_counts = {}
        self.categorical_missing = defaultdict(int)

        for col, stats in baseline.get("categorical", {}).items():
            topk_vals = [item["value"] for item in stats.get("topk", [])]
            self.categorical_topk[col] = topk_vals
            self.categorical_counts[col] = {val: 0 for val in topk_vals}
            self.categorical_counts[col]["OTHER"] = 0

    def update(self, features: Dict[str, object]):
        self.total_samples += 1

        for col in NUMERICAL_FEATURES:
            value = features.get(col)
            if value is None or (isinstance(value, str) and value.strip() == ""):
                self.numeric_missing[col] += 1
                continue
            try:
                val = float(value)
            except (TypeError, ValueError):
                self.numeric_missing[col] += 1
                continue

            self.numeric_sum[col] += val
            self.numeric_sumsq[col] += val * val
            self.numeric_non_missing[col] += 1

            bins = self.numeric_bins.get(col, [0.0, 1.0])
            idx = np.searchsorted(bins, val, side="right") - 1
            idx = max(0, min(idx, len(bins) - 2))
            self.numeric_counts[col][idx] += 1

        for col in CATEGORICAL_FEATURES:
            value = features.get(col)
            if value is None or (isinstance(value, str) and value.strip() == ""):
                self.categorical_missing[col] += 1
                continue
            val = str(value)
            if val in self.categorical_counts[col]:
                self.categorical_counts[col][val] += 1
            else:
                self.categorical_counts[col]["OTHER"] += 1

    def snapshot(self) -> dict:
        total = max(self.total_samples, 1)
        numeric = {}
        categorical = {}

        for col in NUMERICAL_FEATURES:
            missing_rate = self.numeric_missing[col] / total
            non_missing = self.numeric_non_missing[col]
            mean = self.numeric_sum[col] / non_missing if non_missing else float("nan")
            var = (self.numeric_sumsq[col] / non_missing - mean * mean) if non_missing else float("nan")
            bins = self.numeric_bins.get(col, [0.0, 1.0])
            counts = self.numeric_counts.get(col, [0] * (len(bins) - 1))
            total_nm = sum(counts)
            pct = [(c / total_nm) if total_nm > 0 else 0.0 for c in counts]
            numeric[col] = {
                "missing_rate": float(missing_rate),
                "mean": float(mean),
                "var": float(var),
                "p5": float("nan"),
                "p50": float("nan"),
                "p95": float("nan"),
                "hist": {"bins": bins, "pct": pct},
            }

        for col in CATEGORICAL_FEATURES:
            missing_rate = self.categorical_missing[col] / total
            counts = self.categorical_counts.get(col, {})
            total_non_missing = sum(counts.values())
            topk_list = []
            for val in self.categorical_topk.get(col, []):
                pct = (counts.get(val, 0) / total_non_missing) if total_non_missing else 0.0
                topk_list.append({"value": val, "pct": float(pct)})
            other_pct = (counts.get("OTHER", 0) / total_non_missing) if total_non_missing else 0.0
            categorical[col] = {
                "missing_rate": float(missing_rate),
                "topk": topk_list,
                "other_pct": float(other_pct),
            }

        return {
            "numeric": numeric,
            "categorical": categorical,
            "total_rows": int(self.total_samples),
        }


def write_profile(path: str, profile: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def load_profile(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Build baseline profile for drift detection")
    parser.add_argument("--data", required=True)
    parser.add_argument("--sample", type=int, default=200000)
    parser.add_argument("--split_mode", type=str, default="sequential")
    parser.add_argument("--valid_ratio", type=float, default=0.2)

    args = parser.parse_args()

    df = pd.read_csv(
        args.data,
        header=None,
        names=ALL_COLUMNS,
        nrows=args.sample,
        low_memory=False,
    )

    if args.split_mode != "sequential":
        raise ValueError("Only sequential split_mode is supported")

    split_idx = int(len(df) * (1 - args.valid_ratio))
    train_df = df.iloc[:split_idx]
    valid_df = df.iloc[split_idx:]

    baseline_profile = build_profile(valid_df, NUMERICAL_FEATURES, CATEGORICAL_FEATURES)
    baseline_path = os.path.join("reports", "profile_baseline.json")
    write_profile(baseline_path, baseline_profile)

    train_profile = build_profile(train_df, NUMERICAL_FEATURES, CATEGORICAL_FEATURES)
    compare = compare_profiles(baseline_profile, train_profile)

    psi_list = []
    for col, stats in compare.get("numeric", {}).items():
        psi_list.append((col, stats.get("psi", 0.0)))

    psi_list.sort(key=lambda x: x[1], reverse=True)
    top_psi = psi_list[:10]

    os.makedirs("reports", exist_ok=True)
    drift_path = os.path.join("reports", "drift.md")
    with open(drift_path, "w", encoding="utf-8") as f:
        f.write("# Drift Report\n\n")
        f.write("Baseline: valid set (sequential split, last 20%)\n")
        f.write("Comparison: train vs baseline\n\n")
        f.write("## Top 10 PSI (Numeric Features)\n")
        for col, psi_val in top_psi:
            f.write(f"- {col}: PSI={psi_val:.4f}\n")
        f.write("\nThreshold: PSI > 0.2 may indicate meaningful drift.\n")

    print(f"Baseline profile saved to {baseline_path}")
    print(f"Drift report saved to {drift_path}")


if __name__ == "__main__":
    main()
