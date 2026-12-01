"""Ingestion, cleaning, leak-free temporal split, and preprocessing definition."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DATA_PATH = Path("data/creditcard.csv")
TARGET = "Class"
TIME_COL = "Time"
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["Amount"]  # Time is used ONLY for splitting, never as a feature

# Temporal cutoffs, as fractions of the observed time span
TRAIN_END = 0.70
VAL_END = 0.85


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_before = len(df)
    # Exact duplicates could land in both train and test (a leakage path), so drop them
    df = df.drop_duplicates().sort_values(TIME_COL).reset_index(drop=True)
    print(f"Dropped {n_before - len(df)} exact duplicate rows")
    return df


def temporal_split(df: pd.DataFrame):
    """Train = earliest 70% of time, val = next 15%, test = final 15%. No shuffling."""
    t_max = df[TIME_COL].max()
    train_cut, val_cut = TRAIN_END * t_max, VAL_END * t_max
    train = df[df[TIME_COL] <= train_cut]
    val = df[(df[TIME_COL] > train_cut) & (df[TIME_COL] <= val_cut)]
    test = df[df[TIME_COL] > val_cut]
    return train, val, test


def build_preprocessor() -> ColumnTransformer:
    """Unfitted. Fit on TRAIN only (in train.py), then only .transform() elsewhere."""
    amount = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    v_feats = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    pre = ColumnTransformer(
    [("amount", amount, ["Amount"]), ("v", v_feats, V_COLS)],
     remainder="drop",
    verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre


def leakage_audit(train, val, test) -> None:
    assert train[TIME_COL].max() < val[TIME_COL].min(), "train/val time overlap"
    assert val[TIME_COL].max() < test[TIME_COL].min(), "val/test time overlap"
    assert not (set(train.index) & set(val.index)), "row overlap train/val"
    assert not (set(val.index) & set(test.index)), "row overlap val/test"
    assert not (set(train.index) & set(test.index)), "row overlap train/test"
    print("Leakage audit passed: strictly increasing time windows, no shared rows")


def summarize(name: str, d: pd.DataFrame) -> None:
    print(
        f"{name:5s} rows={len(d):>7,}  frauds={int(d[TARGET].sum()):>4}  "
        f"rate={d[TARGET].mean():.4%}  "
        f"time=[{d[TIME_COL].min() / 3600:.1f}h, {d[TIME_COL].max() / 3600:.1f}h]"
    )


if __name__ == "__main__":
    data = load_data()
    tr, va, te = temporal_split(data)
    for n, d in [("train", tr), ("val", va), ("test", te)]:
        summarize(n, d)
    leakage_audit(tr, va, te)