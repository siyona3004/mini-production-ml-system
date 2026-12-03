"""Bootstrap 95% CIs on the test set (row-level resampling, 1,000 draws)."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.data_pipeline import FEATURES, TARGET, load_data, temporal_split

art = Path("artifacts")
meta = json.loads((art / "metadata.json").read_text())
pre = joblib.load(art / "preprocessor.joblib")
_, _, test = temporal_split(load_data())
X, y = pre.transform(test[FEATURES]), test[TARGET].values
models = {"lightgbm": (joblib.load(art / "model.joblib"), meta["threshold"]),
          "logreg": (joblib.load(art / "baseline.joblib"), meta["baseline_threshold"])}
scores = {k: m.predict_proba(X)[:, 1] for k, (m, _) in models.items()}

rng = np.random.default_rng(42)
res = {k: {"pr_auc": [], "precision": [], "recall": []} for k in models}
diff = []
for _ in range(1000):
    idx = rng.integers(0, len(y), len(y))
    if y[idx].sum() == 0:
        continue
    aps = {}
    for k, (_, thr) in models.items():
        s, yy = scores[k][idx], y[idx]
        aps[k] = average_precision_score(yy, s)
        res[k]["pr_auc"].append(aps[k])
        res[k]["precision"].append(precision_score(yy, s >= thr, zero_division=0))
        res[k]["recall"].append(recall_score(yy, s >= thr))
    diff.append(aps["lightgbm"] - aps["logreg"])

for k in res:
    for m, v in res[k].items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"{k:9s} {m:9s} 95% CI [{lo:.3f}, {hi:.3f}]")
lo, hi = np.percentile(diff, [2.5, 97.5])
print(f"PR-AUC difference (lightgbm - logreg): 95% CI [{lo:.3f}, {hi:.3f}]")