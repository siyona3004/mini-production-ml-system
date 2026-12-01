"""Seasonality-matched drift: compare each window with the same hours of day, one day earlier."""
from src.data_pipeline import load_data, temporal_split
from src.drift import drift_table

H = 3600
train, val, test = temporal_split(load_data())
for name, cur in [("validation", val), ("test", test)]:
    t0, t1 = cur["Time"].min() - 24 * H, cur["Time"].max() - 24 * H
    ref = train[(train["Time"] >= t0) & (train["Time"] <= t1)]
    t = drift_table(ref, cur)
    print(f"\n== {name} vs same hours of day 1 (ref rows={len(ref):,}): "
          f"alerts={(t.status == 'ALERT').sum()} warns={(t.status == 'WARN').sum()}")
    print(t.head(5).to_string(index=False, float_format=lambda x: f"{x:.3f}"))