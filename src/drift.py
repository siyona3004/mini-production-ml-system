"""Feature and score drift: PSI + KS against the training reference, with a simulated shift."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import FEATURES, load_data, temporal_split

ART = Path("artifacts")
PSI_WARN, PSI_ALERT, KS_ALERT = 0.10, 0.25, 0.10


def psi(ref, cur, bins=10, eps=1e-4) -> float:
    """Population Stability Index with bin edges taken from the reference quantiles."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        p = psi(ref[col].values, cur[col].values)
        k = float(ks_2samp(ref[col].values, cur[col].values).statistic)
        status = "ALERT" if (p >= PSI_ALERT or k >= KS_ALERT) else ("WARN" if p >= PSI_WARN else "OK")
        rows.append((col, p, k, status))
    return pd.DataFrame(rows, columns=["feature", "psi", "ks_stat", "status"]).sort_values(
        "psi", ascending=False)


if __name__ == "__main__":
    ref = pd.read_csv(ART / "reference_train.csv")
    _, val, test = temporal_split(load_data())
    pre = joblib.load(ART / "preprocessor.joblib")
    model = joblib.load(ART / "model.joblib")

    def logit_scores(df):
        p = model.predict_proba(pre.transform(df[FEATURES]))[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    shifted = test.copy()           # simulated incident: amounts triple, V14 shifts
    shifted["Amount"] = shifted["Amount"] * 3
    shifted["V14"] = shifted["V14"] + 1.5

    ref_scores = logit_scores(ref)
    summary = {}
    for name, cur in [("validation", val), ("test", test), ("simulated_shift", shifted)]:
        t = drift_table(ref, cur)
        t.to_csv(ART / f"drift_{name}.csv", index=False)
        s_psi = psi(ref_scores, logit_scores(cur))
        summary[name] = {
            "n_alert": int((t.status == "ALERT").sum()),
            "n_warn": int((t.status == "WARN").sum()),
            "max_feature_psi": float(t.psi.max()),
            "score_psi": s_psi,
            "fraud_rate": float(cur["Class"].mean()) if "Class" in cur else None,
        }
        print(f"\n== {name}: alerts={summary[name]['n_alert']} warns={summary[name]['n_warn']} "
              f"score_psi={s_psi:.3f}")
        print(t.head(5).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    (ART / "drift_summary.json").write_text(json.dumps(summary, indent=2))