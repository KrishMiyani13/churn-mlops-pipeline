"""End-to-end: generate DB -> SQL features -> train/evaluate -> package artifacts.

    python -m churn.pipeline --rows 20000
"""
from __future__ import annotations

import argparse
import json

from .features import load_features
from .generate_data import generate
from .train import train


def run(db_path: str = "data/telecom.db", out_dir: str = "models", rows: int = 20_000) -> dict:
    stats = generate(db_path, rows)
    df = load_features(db_path)
    meta = train(df, out_dir)
    meta["data"] = stats
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/telecom.db")
    ap.add_argument("--out", default="models")
    ap.add_argument("--rows", type=int, default=20_000)
    a = ap.parse_args()
    print(json.dumps(run(a.db, a.out, a.rows), indent=2))
