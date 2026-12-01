"""Latency percentiles and throughput. Needs the API running on port 8000."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import joblib
import numpy as np

from src.data_pipeline import FEATURES, load_data, temporal_split

URL = "http://127.0.0.1:8000"
N_REQUESTS, N_WARMUP, WORKERS = 500, 20, 8


def pct(a):
    return {f"p{q}_ms": round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)}


def main():
    _, _, test = temporal_split(load_data())
    rows = test.sample(N_REQUESTS + N_WARMUP, random_state=0)
    payloads = [{"transaction_id": f"bench-{i}", **{c: float(r[c]) for c in FEATURES}}
                for i, (_, r) in enumerate(rows.iterrows())]
    warm, work = payloads[:N_WARMUP], payloads[N_WARMUP:]
    out = {"n_requests": N_REQUESTS}

    with httpx.Client(base_url=URL, timeout=10) as c:
        assert c.get("/health").status_code == 200, "API is not running"
        for p in warm:  # warm-up, excluded from stats
            c.post("/predict", json=p)

        # 1) sequential: one client, one request at a time
        lat = []
        t0 = time.perf_counter()
        for p in work:
            s = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - s) * 1000)
            assert r.status_code == 200
        wall = time.perf_counter() - t0
        out["sequential"] = {**pct(lat), "requests_per_sec": round(N_REQUESTS / wall, 1)}

    # 2) concurrent: several clients at once
    def one(p):
        with httpx.Client(base_url=URL, timeout=10) as cc:
            s = time.perf_counter()
            r = cc.post("/predict", json=p)
            return (time.perf_counter() - s) * 1000, r.status_code

    t0 = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(one, work))
    wall = time.perf_counter() - t0
    out["concurrent"] = {"workers": WORKERS, **pct([r[0] for r in res]),
                         "requests_per_sec": round(N_REQUESTS / wall, 1),
                         "error_rate": sum(r[1] != 200 for r in res) / N_REQUESTS}

    # 3) batch: vectorised scoring of the whole test split, no HTTP
    pre = joblib.load("artifacts/preprocessor.joblib")
    model = joblib.load("artifacts/model.joblib")
    X = test[FEATURES]
    t0 = time.perf_counter()
    model.predict_proba(pre.transform(X))
    out["batch"] = {"records": len(X),
                    "records_per_sec": round(len(X) / (time.perf_counter() - t0))}

    Path("artifacts/benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()