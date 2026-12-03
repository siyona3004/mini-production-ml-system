# Mini Production ML System: Credit Card Fraud Detection

End-to-end fraud scoring system: leak-free temporal split, baseline vs LightGBM, FastAPI service with schema validation and fallback, latency/throughput benchmark, and drift monitoring.

Repo: (https://github.com/siyona3004/mini-production-ml-system)

## Results (test set, temporal split)

| Model | PR-AUC | Precision | Recall | FP | FN |
|---|---|---|---|---|---|
| No-skill | 0.0013 | | | | |
| Logistic regression (baseline) | 0.738 | 0.974 | 0.543 | 1 | 32 |
| LightGBM | 0.786 | 0.912 | 0.743 | 5 | 18 |

## Setup (Windows PowerShell; Python 3.14.6 was used)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in `data/`.
(The dataset is not committed because of its size.)

## Reproduce

```powershell
python -m src.data_pipeline        # split summary + leakage audit
python -m src.train                # trains models, writes artifacts/
python -m src.evaluate             # recomputes test metrics from saved artifacts
python make_samples.py             # writes data/sample_legit.json and sample_fraud.json
uvicorn serving.app:app --port 8000
python -m pytest tests -v          # 11 tests
python -m serving.benchmark        # needs the API running
python -m src.drift                # PSI / KS drift tables
```

## Call the API

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body (Get-Content data\sample_legit.json -Raw)
```

Interactive docs: http://127.0.0.1:8000/docs

## Batch scoring

```powershell
python -m serving.predict_batch --input data/sample_batch.csv --output outputs/scored.csv
```
Output columns: transaction_id, fraud_probability, is_fraud, model_used, status (ok or rejected).
Rows that fail the same validation rules as the API are written as rejected instead of stopping the run.

## Structure

```
src/data_pipeline.py   load, dedupe, temporal split, preprocessing definition, leakage audit
src/train.py           baseline + LightGBM, threshold tuning, artifact export
src/evaluate.py        metrics, PR curve; standalone re-evaluation from artifacts
src/drift.py           PSI / KS drift tables
serving/app.py         FastAPI app (/health, /predict), tiered fallback
serving/schemas.py     Pydantic request/response contracts
serving/benchmark.py   latency percentiles and throughput
tests/                 API validation, robustness and fallback tests
artifacts/             serialized models, preprocessor, metrics, reference sample
```

## Design notes

- Temporal split (first 70% / next 15% / final 15% of time); exact duplicates removed first; `Time` is used only for splitting.
- Preprocessors are fitted on the training partition only.
- Class imbalance handled by class-weighted loss and a validation-tuned threshold (no oversampling).
- Fallback: LightGBM, then logistic regression, then HTTP 503 with a manual-review message.
- Benchmark machine: Lenovo laptop, Windows, Python 3.14, single uvicorn worker.

