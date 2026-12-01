"""Fit baseline + LightGBM on TRAIN, tune on VAL, report once on TEST, save artifacts."""
import json
import platform
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data_pipeline import (FEATURES, TARGET, TIME_COL, build_preprocessor,
                               leakage_audit, load_data, temporal_split)
from src.evaluate import (COST_FN, COST_FP, best_f1_threshold, metrics_at,
                          plot_pr_curves)

ART = Path("artifacts")
SEED = 42


def main():
    ART.mkdir(exist_ok=True)
    df = load_data()
    train, val, test = temporal_split(df)
    leakage_audit(train, val, test)

    # Preprocessing is fitted on TRAIN only; val/test are only transformed.
    pre = build_preprocessor()
    X_tr = pre.fit_transform(train[FEATURES]); y_tr = train[TARGET].values
    X_va = pre.transform(val[FEATURES]);       y_va = val[TARGET].values
    X_te = pre.transform(test[FEATURES]);      y_te = test[TARGET].values

    # Baseline 0: no-skill. PR-AUC of a constant score equals the base rate.
    noskill = average_precision_score(y_te, np.zeros(len(y_te)))

    # Baseline 1: class-weighted logistic regression
    base = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    base.fit(X_tr, y_tr)

    # Main model: LightGBM with class-weighted loss (no oversampling)
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    ablation = {}
    candidates = {}
    for w in [1, 5, 20, 100, spw]:
        m = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=15,
            min_child_samples=50, reg_lambda=5.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            scale_pos_weight=w, metric="average_precision",
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        ap = float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))
        candidates[w] = (ap, m)
        ablation[f"{w:.1f}"] = {"val_pr_auc": ap, "best_iteration": int(m.best_iteration_)}
        print(f"scale_pos_weight={w:7.1f}  best_iter={m.best_iteration_:4d}  val PR-AUC={ap:.4f}")
    best_w = max(candidates, key=lambda k: candidates[k][0])
    gbm = candidates[best_w][1]
    (ART / "imbalance_ablation.json").write_text(json.dumps(ablation, indent=2))
    print("chosen scale_pos_weight:", best_w)

    results = {"no_skill_pr_auc_test": float(noskill)}
    test_scores = {}
    for name, model in [("logreg_baseline", base), ("lightgbm", gbm)]:
        s_va = model.predict_proba(X_va)[:, 1]
        s_te = model.predict_proba(X_te)[:, 1]
        thr = best_f1_threshold(y_va, s_va)  # threshold chosen on VAL only
        results[name] = {"val": metrics_at(y_va, s_va, thr),
                         "test": metrics_at(y_te, s_te, thr)}
        test_scores[name] = s_te

    # Artifacts
    joblib.dump(pre, ART / "preprocessor.joblib")
    joblib.dump(gbm, ART / "model.joblib")
    joblib.dump(base, ART / "baseline.joblib")  # also used as a serving fallback
    train[FEATURES].sample(10000, random_state=SEED).to_csv(
        ART / "reference_train.csv", index=False)  # reference for drift checks
    meta = {
        "features": FEATURES,
        "threshold": results["lightgbm"]["test"]["threshold"],
        "baseline_threshold": results["logreg_baseline"]["test"]["threshold"],
        "train_fraud_rate": float(y_tr.mean()),
        "scale_pos_weight": float(best_w),
        "best_iteration": int(gbm.best_iteration_),
        "cost_fn": COST_FN, "cost_fp": COST_FP,
        "train_time_max_s": float(train[TIME_COL].max()),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lgb.__version__},
    }
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2))
    (ART / "metrics.json").write_text(json.dumps(results, indent=2))
    plot_pr_curves(y_te, test_scores, str(ART / "pr_curve_test.png"))

    # Console summary
    print(f"\nNo-skill PR-AUC (test base rate): {noskill:.4f}")
    cols = ["pr_auc", "roc_auc", "precision", "recall", "f1_fraud", "f1_macro",
            "recall_at_p80", "fp", "fn", "cost"]
    for name in ["logreg_baseline", "lightgbm"]:
        for split in ["val", "test"]:
            m = results[name][split]
            print(f"{name:16s} {split:4s} thr={m['threshold']:.3f} " +
                  " ".join(f"{c}={m[c]:.3f}" if isinstance(m[c], float) else f"{c}={m[c]}"
                           for c in cols))


if __name__ == "__main__":
    main()