# Mini Production ML System: Credit Card Fraud Detection

End-to-end fraud scoring system: leak-free temporal split, baseline vs LightGBM, FastAPI service with schema validation and fallback, batch scoring CLI, latency/throughput benchmark, and drift monitoring.

Repo: https://github.com/siyona3004/mini-production-ml-system

## Results (test set, temporal split)

| Model | PR-AUC | Precision | Recall | FP | FN |
|---|---|---|---|---|---|
| No-skill | 0.0013 | | | | |
| Logistic regression (baseline) | 0.738 | 0.974 | 0.543 | 1 | 32 |
| LightGBM | 0.786 | 0.912 | 0.743 | 5 | 18 |

Bootstrap 95% CI for PR-AUC: LightGBM [0.681, 0.870], logistic regression [0.621, 0.854]; the difference [-0.021, 0.120] includes zero.

## Setup

Developed and tested on Windows with Python 3.14.6.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux (equivalent commands, not tested by the author):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in `data/` (not committed because of its size).

The committed `artifacts/` and sample files let you run the API, the batch CLI and the tests **without** the dataset. Retraining, evaluation, the benchmark and drift scripts need `data/creditcard.csv`.

## Reproduce

```powershell
python -m pytest tests -v          # expected: 13 passed (no dataset needed)
uvicorn serving.app:app --port 8000
python -m serving.predict_batch --input data/sample_batch.csv --output outputs/scored.csv
                                   # expected: scored 4998 rows, rejected 2, flagged 4

python -m src.data_pipeline        # split summary + leakage audit
python -m src.train                # retrains models, rewrites artifacts/
python -m src.evaluate             # recomputes test metrics from saved artifacts (PR-AUC 0.7855)
python make_samples.py             # regenerates data/sample_*.json, sample_batch.csv, test_full.csv
python -m serving.benchmark        # needs the API running
python -m src.drift                # PSI / KS drift tables
python -m src.bootstrap_ci         # 95% confidence intervals
```

## Call the API

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body (Get-Content data\sample_legit.json -Raw)
```

The same with curl (macOS/Linux; use `curl.exe` on Windows; not run by the author):

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @data/sample_legit.json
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
src/data_pipeline.py      load, dedupe, temporal split, preprocessing definition, leakage audit
src/train.py              baseline + LightGBM, imbalance ablation, threshold tuning, artifact export
src/evaluate.py           metrics, PR curve; standalone re-evaluation from saved artifacts
src/drift.py              PSI / KS drift tables (+ drift_seasonal.py, drift_check.py)
src/bootstrap_ci.py       bootstrap 95% confidence intervals on test metrics
serving/app.py            FastAPI app (/health, /predict), tiered fallback
serving/schemas.py        Pydantic request/response contracts
serving/predict_batch.py  batch scoring CLI (CSV in, scored CSV out, row-level validation)
serving/benchmark.py      latency percentiles and throughput
tests/                    13 tests: API validation, robustness, fallback, batch CLI
artifacts/                serialized models, preprocessor, metrics, reference sample
data/                     sample payloads and batch file (creditcard.csv is not committed)
make_samples.py           regenerates the sample payloads and batch files
```

## Design notes

- Temporal split (first 70% / next 15% / final 15% of time, about 60% / 21% / 19% of rows); exact duplicates removed first; `Time` is used only for splitting.
- Preprocessors are fitted on the training partition only.
- Class imbalance handled by class-weighted loss and a validation-tuned threshold (no oversampling).
- Fallback: LightGBM, then logistic regression, then HTTP 503 with a manual-review message.
- Benchmark machine: Lenovo laptop, Windows, Python 3.14, single uvicorn worker.