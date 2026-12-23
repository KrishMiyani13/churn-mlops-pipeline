"""Model-serving API.  Run: uvicorn churn.api:app --app-dir src --port 8000   (docs at /docs)"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import FEATURES, derive


class Customer(BaseModel):
    tenure_months: int = Field(ge=0, le=120, examples=[8])
    age: int = Field(ge=18, le=100, examples=[34])
    monthly_charge: float = Field(gt=0, le=500, examples=[72.5])
    avg_minutes: float = Field(ge=0, examples=[210.0])
    avg_data_gb: float = Field(ge=0, examples=[3.2])
    data_trend_ratio: float = Field(ge=0, le=5, description="recent 3-month data use / earlier 3-month use", examples=[0.6])
    late_payments_6m: int = Field(ge=0, le=6, examples=[2])
    tickets_6m: int = Field(ge=0, le=100, examples=[3])
    billing_tickets_6m: int = Field(ge=0, le=100, examples=[1])
    plan: Literal["basic", "standard", "premium"]
    contract: Literal["month-to-month", "one-year", "two-year"]
    payment_method: Literal["credit_card", "bank_transfer", "electronic_check", "upi"]
    city_tier: Literal["1", "2", "3"]


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_band: Literal["low", "medium", "high"]
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    app.state.model = app.state.meta = None
    if (model_dir / "model.joblib").exists():
        app.state.model = joblib.load(model_dir / "model.joblib")
        app.state.meta = json.loads((model_dir / "model_meta.json").read_text())
    yield


app = FastAPI(title="Customer Churn API", version="1.0.0", lifespan=lifespan)


def _score(customers: list[Customer]) -> list[Prediction]:
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded; run `python -m churn.pipeline` first")
    meta, thr = app.state.meta, app.state.meta["threshold"]
    df = derive(pd.DataFrame([c.model_dump() for c in customers]))[FEATURES]
    probs = app.state.model.predict_proba(df)[:, 1]
    return [
        Prediction(
            churn_probability=round(float(p), 4),
            will_churn=bool(p >= thr),
            risk_band="high" if p >= thr else ("medium" if p >= thr / 2 else "low"),
            model_version=meta["model_version"],
        )
        for p in probs
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.get("/model/info")
def model_info() -> dict:
    if app.state.meta is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    m = app.state.meta
    return {k: m[k] for k in ("model_version", "algorithm", "trained_at", "threshold", "test_metrics", "top_features")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest) -> list[Prediction]:
    return _score(req.customers)
