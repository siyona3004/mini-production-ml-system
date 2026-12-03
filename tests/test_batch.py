import json
from pathlib import Path

import pandas as pd

from serving.predict_batch import main

SAMPLE = json.loads(Path("data/sample_legit.json").read_text())


def test_batch_scores_and_rejects(tmp_path):
    rows = [dict(SAMPLE, transaction_id=f"t{i}") for i in range(3)]
    rows.append(dict(SAMPLE, transaction_id="bad", Amount=-5))
    inp, outp = tmp_path / "in.csv", tmp_path / "out.csv"
    pd.DataFrame(rows).to_csv(inp, index=False)
    assert main(["--input", str(inp), "--output", str(outp)]) == 0
    out = pd.read_csv(outp)
    assert list(out["status"]) == ["ok", "ok", "ok", "rejected"]
    assert list(out["transaction_id"]) == ["t0", "t1", "t2", "bad"]


def test_missing_file_returns_error(tmp_path):
    assert main(["--input", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o.csv")]) == 1