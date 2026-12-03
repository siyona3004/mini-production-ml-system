import json
from pathlib import Path

from src.data_pipeline import FEATURES, load_data, temporal_split

_, _, test = temporal_split(load_data())
for name, label in [("legit", 0), ("fraud", 1)]:
    row = test[test["Class"] == label].iloc[0]
    payload = {"transaction_id": f"txn-{name}-001", **{c: float(row[c]) for c in FEATURES}}
    Path(f"data/sample_{name}.json").write_text(json.dumps(payload, indent=2))
    print("wrote", f"data/sample_{name}.json")

batch = test.sample(5000, random_state=0).copy()
batch.insert(0, "transaction_id", [f"txn-{i}" for i in range(len(batch))])
batch = batch[["transaction_id"] + FEATURES].reset_index(drop=True)
batch.loc[0, "Amount"] = -5                    # invalid row: should be rejected
batch.loc[1, [f"V{i}" for i in range(1, 11)]] = float("nan")  # too many missing: rejected
batch.to_csv("data/sample_batch.csv", index=False)

full = test.copy()
full.insert(0, "transaction_id", [f"txn-{i}" for i in range(len(full))])
full[["transaction_id"] + FEATURES].to_csv("data/test_full.csv", index=False)
print("wrote data/sample_batch.csv and data/test_full.csv")