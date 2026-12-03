"""Batch scoring CLI.
Usage: python -m serving.predict_batch --input data/sample_batch.csv --output outputs/scored.csv
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import FEATURES

ART = Path("artifacts")
V_COLS = [f for f in FEATURES if f.startswith("V")]
MAX_MISSING = 5  # same rule as the API
log = logging.getLogger("predict_batch")


def score(X, pre, model, baseline, meta):
    Xt = pre.transform(X)
    try:
        return model.predict_proba(Xt)[:, 1], meta["threshold"], "lightgbm"
    except Exception:
        log.exception("LightGBM failed; falling back to logistic regression")
        return baseline.predict_proba(Xt)[:, 1], meta["baseline_threshold"], "logreg_fallback"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score a CSV of transactions in one vectorised pass.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--id-col", default="transaction_id")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    t_start = time.perf_counter()
    try:
        df = pd.read_csv(args.input)
        pre = joblib.load(ART / "preprocessor.joblib")
        model = joblib.load(ART / "model.joblib")
        baseline = joblib.load(ART / "baseline.joblib")
        meta = json.loads((ART / "metadata.json").read_text())
    except Exception:
        log.exception("Could not read the input file or load artifacts")
        return 1
    log.info("Read %d rows from %s", len(df), args.input)

    absent = [c for c in FEATURES if c not in df.columns]
    if "Amount" in absent:
        log.error("Input has no 'Amount' column; cannot score")
        return 2
    if absent:
        log.warning("Missing columns (treated as missing values): %s", absent)

    if args.id_col in df.columns:
        ids = df[args.id_col].astype(str)
    else:
        log.warning("No '%s' column; using row numbers as IDs", args.id_col)
        ids = pd.Series([f"row-{i}" for i in range(len(df))], index=df.index)

    X = (df.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
           .replace([np.inf, -np.inf], np.nan))
    valid = (X["Amount"].between(0, 1_000_000)) & (X[V_COLS].isna().sum(axis=1) <= MAX_MISSING)

    out = pd.DataFrame({"transaction_id": ids, "fraud_probability": np.nan,
                        "is_fraud": pd.array([pd.NA] * len(df), dtype="boolean"),
                        "model_used": "", "status": "rejected"})
    t_score = time.perf_counter()
    if valid.any():
        p, thr, used = score(X.loc[valid], pre, model, baseline, meta)
        out.loc[valid, "fraud_probability"] = p
        out.loc[valid, "is_fraud"] = p >= thr
        out.loc[valid, "model_used"] = used
        out.loc[valid, "status"] = "ok"
    scoring_s = time.perf_counter() - t_score

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    total_s = time.perf_counter() - t_start
    n_ok, n_flag = int(valid.sum()), int((out["is_fraud"] == True).sum())  # noqa: E712
    log.info("Scored %d rows, rejected %d, flagged %d as fraud", n_ok, len(df) - n_ok, n_flag)
    log.info("Scoring %.3f s (%d records/s); end to end %.3f s; wrote %s",
             scoring_s, round(n_ok / max(scoring_s, 1e-9)), total_s, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())