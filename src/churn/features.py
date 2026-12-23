"""Feature layer: SQL does the heavy joins/aggregations, Pandas adds derived columns."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .generate_data import AS_OF

SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "features.sql"

NUMERIC = ["tenure_months", "age", "monthly_charge", "avg_minutes", "avg_data_gb", "data_trend_ratio",
           "charge_per_gb", "late_payments_6m", "tickets_6m", "billing_tickets_6m"]
CATEGORICAL = ["plan", "contract", "payment_method", "city_tier"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features shared by training and serving (single source of truth => no train/serve skew)."""
    out = df.copy()
    if "data_trend_ratio" not in out:
        out["data_trend_ratio"] = (out["recent_data_gb"] / out["early_data_gb"].replace(0, np.nan)).fillna(1.0)
    out["data_trend_ratio"] = out["data_trend_ratio"].clip(0, 5)
    out["charge_per_gb"] = out["monthly_charge"] / (out["avg_data_gb"] + 0.5)
    return out


def load_features(db_path: str | Path, as_of: str = AS_OF, with_label: bool = True) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql_query(SQL_PATH.read_text(), con, params={"as_of": as_of})
        if with_label:
            labels = pd.read_sql_query("SELECT customer_id, churned FROM churn_labels", con)
            df = df.merge(labels, on="customer_id", how="inner", validate="one_to_one")
    df = derive(df)
    df["city_tier"] = df["city_tier"].astype(str)
    return df
