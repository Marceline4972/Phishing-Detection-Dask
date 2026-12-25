from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishing.api import create_app
from phishing.config import load_config
from phishing.features import RAW_COLS
from phishing.inference import load_bundle, score_batch


def _make_client(tmp_path):
    cfg = load_config()
    return TestClient(create_app(cfg, alert_log_path=tmp_path / "api_alerts.jsonl", dask_scheduler=""))


def test_health_endpoint(tmp_path):
    with _make_client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_name"] == "xgboost_dask"
        assert data["feature_set"] == "engineered"
        assert data["pipeline_version"] == "v2_refined"
        assert "max_f1_oof" in data["thresholds"]


def test_predict_raw_url_benign_and_phishing(tmp_path):
    with _make_client(tmp_path) as client:
        r_good = client.post("/predict", json={"url": "https://www.google.com"})
        assert r_good.status_code == 200
        good = r_good.json()
        assert good["is_phishing"] is False
        assert good["severity"] == "BENIGN"
        assert good["alert_emitted"] is False

        r_bad = client.post(
            "/predict",
            json={"url": "http://login-secure.paypal.verify-account-now.com/auth/update?id=991&token=abc@evil%20"},
        )
        assert r_bad.status_code == 200
        bad = r_bad.json()
        assert bad["is_phishing"] is True
        assert bad["severity"] == "CRITICAL"
        assert bad["alert_emitted"] is True


def test_predict_feature_dict_matches_score_batch(tmp_path):
    bundle = load_bundle(ROOT / "models" / "best_model.joblib")
    row = pd.read_csv(ROOT / "data" / "raw" / "web-page-phishing.csv").iloc[0][RAW_COLS].to_dict()
    expected = float(score_batch(pd.DataFrame([row]), bundle, use_inplace=True, use_fast_features=True)[0])

    with _make_client(tmp_path) as client:
        resp = client.post("/predict", json={"features": row})
        assert resp.status_code == 200
        got = resp.json()["probability"]
        assert np.isclose(got, expected, atol=1e-5)


def test_predict_batch_alerts_and_metrics(tmp_path):
    with _make_client(tmp_path) as client:
        payload = {
            "items": [
                {"url": "https://github.com"},
                {"url": "http://account-verify.microsoft-support-login.xyz/signin/reset?redirect=true&ref=mail"},
                {"url": "http://free-prize-winner.claim-now-bonus.click/win/index.html?id=77&email=user@test.com"},
            ]
        }
        rb = client.post("/predict_batch", json=payload)
        assert rb.status_code == 200
        data = rb.json()
        assert data["count"] == 3
        assert data["flagged_count"] >= 2
        assert data["backend"] == "local"

        ra = client.get("/alerts?limit=10")
        assert ra.status_code == 200
        adata = ra.json()
        assert adata["stats"]["alerts_emitted"] >= 2
        assert len(adata["alerts"]) >= 2

        rm = client.get("/metrics")
        assert rm.status_code == 200
        assert "phishing_requests_total" in rm.text
        assert "phishing_predictions_total" in rm.text
        assert "phishing_inference_latency_seconds" in rm.text


def test_predict_invalid_payload_returns_422(tmp_path):
    with _make_client(tmp_path) as client:
        resp = client.post("/predict", json={})
        assert resp.status_code == 422


def test_dashboard_endpoint(tmp_path):
    with _make_client(tmp_path) as client:
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "Phishing Detection" in resp.text
        assert "/predict" in resp.text
        assert "/alerts" in resp.text
        assert "Sample Phishing" in resp.text
        assert "Sample Benign" in resp.text
        assert "Run Mixed Batch" in resp.text
