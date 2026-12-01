"""Metric calculations, threshold selection, PR curves."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

# Assumed business costs (state these as assumptions in the report)
COST_FN = 100.0  # a missed fraud costs ~100 (chargeback + loss)
COST_FP = 5.0    # a false alert costs ~5 (manual review + customer friction)


def best_f1_threshold(y_true, scores) -> float:
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def recall_at_precision(y_true, scores, min_precision=0.80) -> float:
    p, r, _ = precision_recall_curve(y_true, scores)
    ok = p[:-1] >= min_precision
    return float(r[:-1][ok].max()) if ok.any() else 0.0


def metrics_at(y_true, scores, thr) -> dict:
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(thr),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1_fraud": float(f1_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro")),
        "recall_at_p80": recall_at_precision(y_true, scores, 0.80),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost": float(fn * COST_FN + fp * COST_FP),
    }


def plot_pr_curves(y_true, score_dict: dict, path: str) -> None:
    plt.figure(figsize=(6, 4.5))
    for name, s in score_dict.items():
        p, r, _ = precision_recall_curve(y_true, s)
        plt.plot(r, p, label=f"{name} (PR-AUC={average_precision_score(y_true, s):.3f})")
    plt.axhline(np.mean(y_true), ls="--", c="grey", label="no-skill (base rate)")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (test set)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()

if __name__ == "__main__":
        import json
        from pathlib import Path

        import joblib

        from src.data_pipeline import FEATURES, TARGET, load_data, temporal_split

        art = Path("artifacts")
        meta = json.loads((art / "metadata.json").read_text())
        pre = joblib.load(art / "preprocessor.joblib")
        model = joblib.load(art / "model.joblib")

        _, _, test = temporal_split(load_data())
        scores = model.predict_proba(pre.transform(test[FEATURES]))[:, 1]
        m = metrics_at(test[TARGET].values, scores, meta["threshold"])
        print("Test metrics recomputed from saved artifacts:")
        for k, v in m.items():
            print(f"  {k:14s} {v}")