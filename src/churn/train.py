"""Train, compare, evaluate and package the churn model.

Split: 60% train / 20% validation (model + threshold selection) / 20% test (final, untouched report).
Artifacts (models/): model.joblib, model_meta.json, reference_stats.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .drift import build_reference
from .features import CATEGORICAL, FEATURES, NUMERIC, TARGET

SEED = 42


def make_pipeline(estimator) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", pre), ("model", estimator)])


def best_threshold(y_true, proba) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(pipe: Pipeline, X, y, threshold: float) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = proba >= threshold
    return {
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
    }


def train(df: pd.DataFrame, out_dir: str | Path = "models") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "hist_gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_depth=4,
                                                                 l2_regularization=1.0, random_state=SEED),
    }
    val_auc = {}
    fitted = {}
    for name, est in candidates.items():
        pipe = make_pipeline(est).fit(X_tr, y_tr)
        fitted[name] = pipe
        val_auc[name] = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
    best = max(val_auc, key=val_auc.get)

    threshold = best_threshold(y_val, fitted[best].predict_proba(X_val)[:, 1])
    test_metrics = {name: evaluate(p, X_test, y_test, best_threshold(y_val, p.predict_proba(X_val)[:, 1]))
                    for name, p in fitted.items()}

    imp = permutation_importance(fitted[best], X_test, y_test, scoring="roc_auc", n_repeats=3, random_state=SEED)
    top = sorted(zip(FEATURES, imp.importances_mean), key=lambda t: -t[1])[:6]

    final = make_pipeline(candidates[best].__class__(**candidates[best].get_params())).fit(
        pd.concat([X_tr, X_val]), pd.concat([y_tr, y_val]))
    joblib.dump(final, out_dir / "model.joblib")

    trained_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "model_version": f"{best}-{trained_at}",
        "algorithm": best,
        "trained_at": trained_at,
        "threshold": round(threshold, 2),
        "rows": {"train": len(X_tr), "validation": len(X_val), "test": len(X_test)},
        "churn_rate": round(float(y.mean()), 4),
        "validation_roc_auc": {k: round(v, 4) for k, v in val_auc.items()},
        "test_metrics": test_metrics,
        "top_features": [{"feature": f, "auc_drop": round(float(v), 4)} for f, v in top],
        "features": {"numeric": NUMERIC, "categorical": CATEGORICAL},
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "reference_stats.json").write_text(json.dumps(build_reference(X_tr, NUMERIC), indent=2))
    return meta
