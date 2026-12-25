from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishing.config import load_config
from phishing.features import RAW_COLS
from phishing.inference import classify_severity, load_bundle, score_batch
from phishing.streaming import (
    AlertManager,
    FileReplaySource,
    JsonlAlertSink,
    RealtimePhishingPipeline,
    URLCrawlerSource,
    WebhookAlertSink,
    extract_url_features,
    extract_urls_batch,
)


def test_extract_url_features_clean_and_phishing():
    clean = extract_url_features("https://google.com")
    assert list(clean.keys()) == RAW_COLS
    assert clean["url_length"] == 10
    assert clean["n_dots"] == 1
    assert clean["n_slash"] == 0
    assert clean["n_redirection"] == -1

    phish_url = "http://login-secure.paypal.verify-account.com/auth/update?id=1&token=abc@evil%20"
    phish = extract_url_features(phish_url)
    assert phish["url_length"] == len(phish_url) - len("http://")
    assert phish["n_dots"] == 3
    assert phish["n_hypens"] == 2
    assert phish["n_slash"] == 2
    assert phish["n_questionmark"] == 1
    assert phish["n_equal"] == 2
    assert phish["n_and"] == 1
    assert phish["n_at"] == 1
    assert phish["n_percent"] == 1
    assert phish["n_redirection"] == -1

    batch_df = extract_urls_batch(["https://google.com", phish_url])
    assert list(batch_df.columns) == ["url"] + RAW_COLS
    assert len(batch_df) == 2


def test_score_batch_inplace_matches_predict_proba():
    bundle = load_bundle(ROOT / "models" / "best_model.joblib")
    raw = pd.read_csv(ROOT / "data" / "raw" / "web-page-phishing.csv").head(200)[RAW_COLS]
    p_inplace = score_batch(raw, bundle, use_inplace=True)
    p_standard = score_batch(raw, bundle, use_inplace=False)
    assert p_inplace.shape == (200,)
    assert np.allclose(p_inplace, p_standard, atol=1e-5, rtol=1e-5)


def test_alert_manager_tiers_dedup_jsonl_and_webhook(tmp_path):
    received = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            received.append(json.loads(body.decode("utf-8")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        log_file = tmp_path / "alerts.jsonl"
        am = AlertManager(
            sinks=[JsonlAlertSink(log_file), WebhookAlertSink(f"http://127.0.0.1:{port}/hook")],
            severity_thresholds={"medium": 0.31, "high": 0.52, "critical": 0.85},
            alert_threshold=0.52,
            cooldown_seconds=60.0,
        )
        assert classify_severity(0.10) == "BENIGN"
        assert classify_severity(0.40) == "MEDIUM"
        assert classify_severity(0.60) == "HIGH"
        assert classify_severity(0.92) == "CRITICAL"

        assert am.evaluate(event_id="e0", probability=0.40, url="https://benign.example") is None
        a1 = am.evaluate(event_id="e1", probability=0.65, url="http://bad.example/a")
        a1_dup = am.evaluate(event_id="e2", probability=0.90, url="http://bad.example/a")
        a2 = am.evaluate(event_id="e3", probability=0.95, url="http://bad.example/b")

        assert a1 is not None and a1.severity == "HIGH"
        assert a1_dup is None  # suppressed by cooldown
        assert a2 is not None and a2.severity == "CRITICAL"

        stats = am.stats()
        assert stats["alerts_emitted"] == 2
        assert stats["alerts_suppressed"] == 1
        assert stats["sink_errors"] == 0
        assert stats["by_severity"]["HIGH"] == 1
        assert stats["by_severity"]["CRITICAL"] == 1

        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert len(received) == 2
        assert received[1]["severity"] == "CRITICAL"
    finally:
        server.shutdown()
        server.server_close()


def test_realtime_pipeline_replay_and_urls_end_to_end(tmp_path, dask_test_client):
    cfg = load_config()
    am = AlertManager(
        sinks=[JsonlAlertSink(tmp_path / "stream_alerts.jsonl")],
        alert_threshold=0.52,
        cooldown_seconds=0.0,
    )
    pipe = RealtimePhishingPipeline(cfg, client=dask_test_client, alert_manager=am)

    replay_src = FileReplaySource(cfg["paths"]["raw_csv"], max_events=400)
    res_replay = pipe.run(replay_src, batch_size=128, write_summary=False)
    assert res_replay["events_processed"] == 400
    assert res_replay["batches_processed"] >= 3
    assert res_replay["throughput_eps"] > 0
    assert "live_metrics" in res_replay
    assert 0.0 <= res_replay["live_metrics"]["f1"] <= 1.0

    url_src = URLCrawlerSource([
        "https://www.google.com",
        "http://login-secure.paypal.verify-account.com/auth/update?id=1&token=abc@evil%20",
    ])
    res_urls = pipe.run(url_src, batch_size=16, write_summary=False)
    assert res_urls["events_processed"] == 2
    assert res_urls["flagged_events"] >= 1
