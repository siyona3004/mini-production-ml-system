import json
from pathlib import Path

from src.data_pipeline import FEATURES, load_data, temporal_split

_, _, test = temporal_split(load_data())
for name, label in [("legit", 0), ("fraud", 1)]:
    row = test[test["Class"] == label].iloc[0]
    payload = {"transaction_id": f"txn-{name}-001", **{c: float(row[c]) for c in FEATURES}}
    Path(f"data/sample_{name}.json").write_text(json.dumps(payload, indent=2))
    print("wrote", f"data/sample_{name}.json")