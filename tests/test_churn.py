import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.drift import build_reference, check_drift
from churn.features import FEATURES, TARGET, load_features
from churn.pipeline import run


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("churn")
    meta = run(str(tmp / "t.db"), str(tmp / "models"), rows=6000)
    return tmp, meta


def test_features_one_row_per_customer_and_no_label_leak(trained):
    tmp, _ = trained
    df = load_features(tmp / "t.db")
    assert df["customer_id"].is_unique and len(df) == 6000
    assert TARGET not in FEATURES and "customer_id" not in FEATURES
    assert df[FEATURES].isna().sum().sum() == 0


def test_model_beats_chance_and_artifacts_saved(trained):
    tmp, meta = trained
    best = meta["algorithm"]
    assert meta["test_metrics"][best]["roc_auc"] > 0.75
    for f in ("model.joblib", "model_meta.json", "reference_stats.json"):
        assert (tmp / "models" / f).exists()
    assert 0.05 <= meta["threshold"] <= 0.95


CUSTOMER = {
    "tenure_months": 3, "age": 29, "monthly_charge": 85.0, "avg_minutes": 180.0, "avg_data_gb": 2.0,
    "data_trend_ratio": 0.4, "late_payments_6m": 3, "tickets_6m": 4, "billing_tickets_6m": 2,
    "plan": "premium", "contract": "month-to-month", "payment_method": "electronic_check", "city_tier": "1",
}


@pytest.fixture()
def client(trained, monkeypatch):
    tmp, _ = trained
    monkeypatch.setenv("MODEL_DIR", str(tmp / "models"))
    from churn.api import app
    with TestClient(app) as c:
        yield c


def test_api_predict_and_risk_ordering(client):
    risky = client.post("/predict", json=CUSTOMER).json()
    safe = client.post("/predict", json={**CUSTOMER, "tenure_months": 60, "contract": "two-year", "late_payments_6m": 0,
                                         "tickets_6m": 0, "billing_tickets_6m": 0, "data_trend_ratio": 1.3,
                                         "payment_method": "credit_card", "monthly_charge": 40.0}).json()
    assert risky["churn_probability"] > safe["churn_probability"]
    assert risky["risk_band"] in {"medium", "high"} and safe["risk_band"] == "low"


def test_api_validation_and_batch_and_info(client):
    assert client.post("/predict", json={**CUSTOMER, "contract": "weekly"}).status_code == 422
    assert client.post("/predict", json={**CUSTOMER, "age": 5}).status_code == 422
    batch = client.post("/predict/batch", json={"customers": [CUSTOMER, CUSTOMER]}).json()
    assert len(batch) == 2
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
    assert "test_metrics" in client.get("/model/info").json()
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_drift_detects_shift_but_not_noise():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"x": rng.normal(50, 10, 20_000)})
    ref = build_reference(train, ["x"])
    same = check_drift(ref, pd.DataFrame({"x": rng.normal(50, 10, 5_000)}))
    shifted = check_drift(ref, pd.DataFrame({"x": rng.normal(65, 10, 5_000)}))
    assert same.loc[0, "status"] == "ok" and same.loc[0, "psi"] < 0.1
    assert shifted.loc[0, "status"] == "DRIFT"
