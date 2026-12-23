# Project 3: Customer Churn, End-to-End ML Pipeline and API

**SQL feature engineering → scikit-learn model → FastAPI serving → Docker → CI/CD → drift monitoring.**

```
SQLite "operational DB" ──SQL features (CTEs, joins, aggregates)──► Pandas derive() ──► sklearn Pipeline
 customers · usage · tickets                                         (shared with API: no train/serve skew)
                                                                              │ 60/20/20 split, model + threshold chosen on validation
                              models/ model.joblib · model_meta.json · reference_stats.json
                                                                              ▼
              FastAPI  /predict  /predict/batch  /model/info  /health  ──► Docker ──► GitHub Actions ──► Cloud Run / ECS
                                                                              ▲
                                       PSI drift check on new data (python -m churn.drift)
```

## Run it
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m churn.pipeline --rows 20000                   # build DB, features, train, save artifacts
uvicorn churn.api:app --app-dir src --port 8000         # open http://127.0.0.1:8000/docs
pytest -q                                               # 5 tests
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```
Example call:
```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"tenure_months":3,"age":29,
 "monthly_charge":85,"avg_minutes":180,"avg_data_gb":2,"data_trend_ratio":0.4,"late_payments_6m":3,
 "tickets_6m":4,"billing_tickets_6m":2,"plan":"premium","contract":"month-to-month",
 "payment_method":"electronic_check","city_tier":"1"}'
```

## Measured results (20,000 customers, 19.2% churn, held-out test set of 4,000)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression (selected) | **0.788** | 0.471 | 0.427 | 0.563 | 0.485 |
| Hist. gradient boosting | 0.781 | 0.468 | 0.359 | 0.736 | 0.483 |

Top drivers by permutation importance: contract type, tenure, monthly charge, data-usage trend. The simpler model won on validation AUC, so it was selected (and is cheaper to serve).

## Engineering practices shown
- Features in SQL with a point-in-time parameter; label joined separately; test asserts no label leakage.
- Threshold chosen on validation, final numbers reported on an untouched test set.
- One `derive()` function used by both training and serving.
- Strict request validation (Pydantic `Literal`, numeric bounds) and a 503 when no model is loaded.
- PSI drift monitor (tested to flag a shifted distribution and ignore noise).
- CI: lint (ruff), tests, Docker build and container smoke test; Cloud Run deploy job as an opt-in template.

## Honest notes
- Data is **synthetic**, generated with known relationships, so the metrics show the pipeline works, not real-world performance.
- The Docker build, GitHub Actions workflow and Cloud Run deploy were not executed in the authoring sandbox. Push it to your own repo and watch the Actions run go green before claiming CI/CD.
