"""Data-drift monitoring with the Population Stability Index (PSI).

PSI < 0.1 stable | 0.1-0.2 moderate shift | > 0.2 significant drift (investigate / retrain)

    python -m churn.drift --current new_batch.csv --reference models/reference_stats.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

EPS = 1e-4


def build_reference(df: pd.DataFrame, cols: list[str], bins: int = 10) -> dict:
    ref = {}
    for c in cols:
        edges = np.unique(np.quantile(df[c].dropna(), np.linspace(0, 1, bins + 1)[1:-1]))
        counts = np.bincount(np.digitize(df[c].dropna(), edges), minlength=len(edges) + 1)
        ref[c] = {"edges": edges.tolist(), "expected": (counts / counts.sum()).tolist()}
    return ref


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check_drift(reference: dict, current: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    rows = []
    for col, r in reference.items():
        counts = np.bincount(np.digitize(current[col].dropna(), r["edges"]), minlength=len(r["edges"]) + 1)
        value = psi(np.array(r["expected"]), counts / max(counts.sum(), 1))
        rows.append({"feature": col, "psi": round(value, 4),
                     "status": "DRIFT" if value > threshold else ("warn" if value > 0.1 else "ok")})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True, help="CSV with the same feature columns as training")
    ap.add_argument("--reference", default="models/reference_stats.json")
    a = ap.parse_args()
    report = check_drift(json.load(open(a.reference)), pd.read_csv(a.current))
    print(report.to_string(index=False))
    raise SystemExit(1 if (report["status"] == "DRIFT").any() else 0)


if __name__ == "__main__":
    main()
