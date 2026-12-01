"""FastAPI service: /health and /predict. Artifacts are loaded once at startup."""
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import PredictionRequest, PredictionResponse
from src.data_pipeline import FEATURES

ART = Path("artifacts")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fraud-api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pre"] = joblib.load(ART / "preprocessor.joblib")
    state["model"] = joblib.load(ART / "model.joblib")
    state["baseline"] = joblib.load(ART / "baseline.joblib")
    state["meta"] = json.loads((ART / "metadata.json").read_text())
    log.info("Artifacts loaded")
    yield
    state.clear()


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


def to_frame(req) -> pd.DataFrame:
    row = {f: getattr(req, f) for f in FEATURES}
    return pd.DataFrame([row], columns=FEATURES).astype(float)  # None -> NaN


def score(req):
    """Tiered scoring: LightGBM -> logistic-regression fallback -> 503."""
    meta, X = state["meta"], to_frame(req)
    try:
        p = float(state["model"].predict_proba(state["pre"].transform(X))[0, 1])
        return p, meta["threshold"], "lightgbm"
    except Exception:
        log.exception("Primary model failed, trying baseline")
    try:
        p = float(state["baseline"].predict_proba(state["pre"].transform(X))[0, 1])
        return p, meta["baseline_threshold"], "logreg_fallback"
    except Exception:
        log.exception("Baseline failed too")
    raise HTTPException(status_code=503,
                        detail="Scoring unavailable; route this transaction to manual review")


@app.get("/health")
def health():
    if not all(k in state for k in ("pre", "model", "baseline", "meta")):
        raise HTTPException(status_code=503, detail="Artifacts not loaded")
    return {"status": "ok", "threshold": state["meta"]["threshold"],
            "versions": state["meta"]["versions"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    t0 = time.perf_counter()
    p, thr, used = score(req)
    return PredictionResponse(
        transaction_id=req.transaction_id, fraud_probability=p, is_fraud=p >= thr,
        threshold=thr, model_used=used,
        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
    )