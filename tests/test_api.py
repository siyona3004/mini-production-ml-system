import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving import app as app_module

SAMPLE = json.loads(Path("data/sample_legit.json").read_text())


class Broken:
    def predict_proba(self, X):
        raise RuntimeError("simulated model failure")


@pytest.fixture
def client():
    with TestClient(app_module.app) as c:  # triggers artifact loading
        yield c


def payload(**changes):
    p = copy.deepcopy(SAMPLE)
    p.update(changes)
    return p


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_valid_prediction(client):
    r = client.post("/predict", json=SAMPLE)
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["model_used"] == "lightgbm"


def test_negative_amount_rejected(client):
    assert client.post("/predict", json=payload(Amount=-5)).status_code == 422


def test_unknown_field_rejected(client):
    assert client.post("/predict", json=payload(foo=1)).status_code == 422


def test_wrong_type_rejected(client):
    assert client.post("/predict", json=payload(V1="abc")).status_code == 422


def test_missing_transaction_id_rejected(client):
    p = payload()
    del p["transaction_id"]
    assert client.post("/predict", json=p).status_code == 422


def test_few_missing_features_are_imputed(client):
    p = payload()
    for k in ["V1", "V2", "V3"]:
        del p[k]
    r = client.post("/predict", json=p)
    assert r.status_code == 200 and 0.0 <= r.json()["fraud_probability"] <= 1.0


def test_too_many_missing_features_rejected(client):
    p = payload()
    for i in range(1, 11):
        del p[f"V{i}"]
    assert client.post("/predict", json=p).status_code == 422


def test_extreme_outlier_amount_still_scores(client):
    r = client.post("/predict", json=payload(Amount=999_999.0))
    assert r.status_code == 200 and 0.0 <= r.json()["fraud_probability"] <= 1.0


def test_fallback_to_baseline_when_model_fails(client, monkeypatch):
    monkeypatch.setitem(app_module.state, "model", Broken())
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200 and r.json()["model_used"] == "logreg_fallback"


def test_503_when_everything_fails(client, monkeypatch):
    monkeypatch.setitem(app_module.state, "model", Broken())
    monkeypatch.setitem(app_module.state, "baseline", Broken())
    assert client.post("/predict", json=SAMPLE).status_code == 503