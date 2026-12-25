"""Task 5: Run the Dask real-time phishing detection streaming pipeline.

Modes:
  replay         Replay rows from data/processed/test.parquet (or raw CSV)
  urls           Classify a list of raw URLs (built-in samples or --urls-file)
  kafka          Consume events from Apache Kafka and publish alerts to alert topic
  produce-kafka  Publish sample URLs or replay rows into Apache Kafka
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dask.distributed import Client

from phishing.config import load_config
from phishing.inference import load_bundle, resolve_threshold
from phishing.streaming import (
    FileReplaySource,
    KafkaAlertSink,
    KafkaSource,
    RealtimePhishingPipeline,
    URLCrawlerSource,
    publish_to_kafka,
)
from phishing.streaming.alerts import build_default_alert_manager

SAMPLE_URLS = [
    "https://www.google.com",
    "https://github.com",
    "https://en.wikipedia.org/wiki/Phishing",
    "https://docs.python.org/3/",
    "http://login-secure.paypal.verify-account-now.com/auth/update?id=991&token=abc@evil%20",
    "http://192.168.1.10/bank-security-check/confirm_password.php?user=admin&session=12345",
    "http://account-verify.microsoft-support-login.xyz/signin/reset?redirect=true&ref=mail",
    "https://www.apple.com",
    "http://free-prize-winner.claim-now-bonus.click/win/index.html?id=77&email=user@test.com",
    "https://stackoverflow.com/questions",
]


def parse_args():
    p = argparse.ArgumentParser(description="Run Dask real-time phishing detection pipeline (Task 5)")
    p.add_argument("--mode", choices=["replay", "urls", "kafka", "produce-kafka"], default="replay")
    p.add_argument("--input", type=str, default=None, help="Path to Parquet/CSV for replay mode")
    p.add_argument("--urls-file", type=str, default=None, help="Text file with one URL per line")
    p.add_argument("--fetch-redirects", action="store_true", help="Probe live HTTP redirects (HEAD)")
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-wait-ms", type=float, default=None)
    p.add_argument("--rate", type=float, default=None, help="Replay throttle in events/sec")
    p.add_argument("--operating-point", type=str, default=None, help="default_0.5 | max_f1_oof | recall>=0.95_oof | float")
    p.add_argument("--bootstrap-servers", type=str, default=None)
    p.add_argument("--input-topic", type=str, default=None)
    p.add_argument("--alert-topic", type=str, default=None)
    p.add_argument("--webhook-url", type=str, default=None)
    p.add_argument("--no-console-alerts", action="store_true")
    p.add_argument("--idle-exit-polls", type=int, default=None, help="Exit Kafka consumer after N empty polls")
    p.add_argument(
        "--scheduler",
        type=str,
        default=os.getenv("DASK_SCHEDULER_ADDRESS"),
        help="Remote Dask scheduler address (e.g. tcp://dask-scheduler:8786)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    scfg = cfg.get("streaming", {})
    kcfg = scfg.get("kafka", {})
    bootstrap = args.bootstrap_servers or kcfg.get("bootstrap_servers", "localhost:9092")
    in_topic = args.input_topic or kcfg.get("input_topic", "phishing.urls")
    alert_topic = args.alert_topic or kcfg.get("alert_topic", "phishing.alerts")

    if args.mode == "produce-kafka":
        if args.urls_file or not args.input:
            src = URLCrawlerSource(
                args.urls_file if args.urls_file else SAMPLE_URLS,
                fetch_redirects=args.fetch_redirects,
                timeout=float(scfg.get("crawler_timeout_s", 3.0)),
            )
            events = [{"event_id": e["event_id"], "url": e["url"], "features": e["features"]} for e in src]
        else:
            events = list(FileReplaySource(args.input, max_events=args.max_events or 100))
        sent = publish_to_kafka(bootstrap, in_topic, events)
        print(f"Published {sent} events to Kafka topic '{in_topic}' at {bootstrap}")
        return

    bundle = load_bundle(ROOT / scfg.get("model_path", "models/best_model.joblib"))
    op = args.operating_point if args.operating_point is not None else scfg.get("operating_point", "max_f1_oof")
    threshold = resolve_threshold(bundle, op)

    kafka_sink = KafkaAlertSink(bootstrap, topic=alert_topic) if args.mode == "kafka" else None
    am = build_default_alert_manager(
        cfg,
        threshold,
        console=False if args.no_console_alerts else None,
        webhook_url=args.webhook_url,
        kafka_sink=kafka_sink,
    )

    if args.mode == "replay":
        default_parquet = cfg["paths"]["processed_dir"] / "test.parquet"
        in_path = Path(args.input) if args.input else (
            default_parquet if default_parquet.exists() else cfg["paths"]["raw_csv"]
        )
        source = FileReplaySource(in_path, max_events=args.max_events, rate_per_sec=args.rate)
    elif args.mode == "urls":
        source = URLCrawlerSource(
            args.urls_file if args.urls_file else SAMPLE_URLS,
            fetch_redirects=args.fetch_redirects,
            timeout=float(scfg.get("crawler_timeout_s", 3.0)),
        )
    else:
        source = KafkaSource(
            bootstrap_servers=bootstrap,
            topic=in_topic,
            group_id=kcfg.get("group_id", "phishing-dask-detector"),
            max_events=args.max_events,
            fetch_redirects=args.fetch_redirects,
            crawler_timeout_s=float(scfg.get("crawler_timeout_s", 3.0)),
            idle_exit_polls=args.idle_exit_polls,
        )

    remote_client = Client(args.scheduler) if args.scheduler else None
    if remote_client is not None:
        print(f"[dask] connected to remote scheduler: {args.scheduler}", flush=True)
    pipeline = RealtimePhishingPipeline(cfg, client=remote_client, alert_manager=am)
    try:
        summary = pipeline.run(
            source,
            batch_size=args.batch_size,
            max_wait_ms=args.max_wait_ms,
            operating_point=threshold,
        )
    finally:
        am.close()
        if remote_client is not None:
            remote_client.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
