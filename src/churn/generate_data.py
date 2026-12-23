"""Create an operational telecom database (SQLite) with realistic relationships between behaviour and churn.

Tables: customers, usage (6 monthly rows per customer), support_tickets, churn_labels
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

AS_OF = "2026-01-01"


def generate(db_path: str | Path, n: int = 20_000, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20])
    plan = rng.choice(["basic", "standard", "premium"], n, p=[0.4, 0.4, 0.2])
    payment = rng.choice(["credit_card", "bank_transfer", "electronic_check", "upi"], n)
    city_tier = rng.choice(["1", "2", "3"], n, p=[0.4, 0.35, 0.25])
    age = rng.integers(18, 80, n)
    tenure = np.clip(rng.exponential(24, n).astype(int) + 1, 1, 72)
    charge = (np.select([plan == "basic", plan == "standard"], [30, 55], 85) + rng.normal(0, 6, n)).clip(10).round(2)

    base_data = rng.lognormal(1.5, 0.5, n) * np.select([plan == "basic", plan == "standard"], [0.7, 1.0], 1.5)
    base_min = rng.lognormal(5.2, 0.4, n)
    slope = rng.normal(-0.02, 0.08, n)  # monthly trend in data usage (negative = disengaging)
    months = np.arange(1, 7)
    factor = np.clip(1 + slope[:, None] * (months[None, :] - 1), 0.05, None)
    data_gb = (base_data[:, None] * factor * rng.lognormal(0, 0.1, (n, 6))).round(2)
    minutes = (base_min[:, None] * rng.lognormal(0, 0.1, (n, 6))).round(1)
    late = (rng.random((n, 6)) < np.where(payment == "electronic_check", 0.10, 0.04)[:, None]).astype(int)
    tickets = rng.poisson(np.where(contract == "month-to-month", 1.0, 0.6))

    logit = (
        -2.35 + 1.2 * (contract == "month-to-month") - 0.8 * (contract == "two-year")
        + 0.30 * tickets - 0.025 * tenure + 0.45 * late.sum(1) - 5.0 * slope
        + 0.015 * (charge - 50) + 0.35 * (payment == "electronic_check")
    )
    churned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    ids = np.arange(1, n + 1)
    signup = (pd.Timestamp(AS_OF) - pd.to_timedelta(tenure * 30.44, "D")).strftime("%Y-%m-%d")
    customers = pd.DataFrame({"customer_id": ids, "signup_date": signup, "plan": plan, "contract": contract,
                              "payment_method": payment, "city_tier": city_tier, "age": age, "monthly_charge": charge})
    usage = pd.DataFrame({
        "customer_id": np.repeat(ids, 6), "month_idx": np.tile(months, n),
        "minutes": minutes.ravel(), "data_gb": data_gb.ravel(), "late_payment": late.ravel(),
    })
    t_ids = np.repeat(ids, tickets)
    tix = pd.DataFrame({"ticket_id": np.arange(1, len(t_ids) + 1), "customer_id": t_ids,
                        "category": rng.choice(["billing", "technical", "network"], len(t_ids), p=[0.35, 0.35, 0.30])})
    labels = pd.DataFrame({"customer_id": ids, "churned": churned})

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as con:
        for name, df in [("customers", customers), ("usage", usage), ("support_tickets", tix), ("churn_labels", labels)]:
            df.to_sql(name, con, index=False)
        con.execute("CREATE INDEX idx_usage_customer ON usage(customer_id)")
        con.execute("CREATE INDEX idx_tix_customer ON support_tickets(customer_id)")
    return {"customers": n, "usage_rows": len(usage), "tickets": len(tix), "churn_rate": round(float(churned.mean()), 4)}
