"""Pluggable event sources for real-time phishing detection (replay, crawler, Kafka)."""
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import pandas as pd

from ..features import RAW_COLS, TARGET
from .url_extractor import extract_url_features


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_event(
    features: dict,
    *,
    url: str | None = None,
    true_label: int | None = None,
    source: str = "unknown",
    event_id: str | None = None,
    timestamp: str | None = None,
) -> dict:
    return {
        "event_id": event_id or uuid.uuid4().hex[:12],
        "timestamp": timestamp or _utc_iso(),
        "url": url,
        "features": features,
        "true_label": int(true_label) if true_label is not None else None,
        "source": source,
    }


class FileReplaySource:
    """Replay rows from a Parquet or CSV dataset as a timed event stream."""

    def __init__(
        self,
        path: str | Path,
        max_events: int | None = None,
        rate_per_sec: float | None = None,
        shuffle: bool = False,
        seed: int = 42,
    ):
        self.path = Path(path)
        self.max_events = max_events
        self.rate_per_sec = rate_per_sec
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self) -> Iterator[dict]:
        if self.path.suffix.lower() == ".parquet":
            df = pd.read_parquet(self.path)
        else:
            df = pd.read_csv(self.path)
            df.columns = [c.strip() for c in df.columns]

        if self.shuffle:
            df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        if self.max_events is not None:
            df = df.head(int(self.max_events))

        interval = (1.0 / self.rate_per_sec) if self.rate_per_sec and self.rate_per_sec > 0 else 0.0
        has_target = TARGET in df.columns
        has_url = "url" in df.columns
        feature_cols = [c for c in RAW_COLS if c in df.columns]

        records = df[feature_cols + ([TARGET] if has_target else []) + (["url"] if has_url else [])].to_dict(
            orient="records"
        )
        t_start = time.perf_counter()
        for idx, rec in enumerate(records):
            if interval > 0:
                target_t = t_start + idx * interval
                wait = target_t - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            feats = {c: rec[c] for c in feature_cols}
            label = rec[TARGET] if has_target else None
            url = str(rec["url"]) if has_url else None
            yield _make_event(
                feats,
                url=url,
                true_label=label,
                source=f"replay:{self.path.name}",
                event_id=f"replay-{idx}",
            )


class URLCrawlerSource:
    """Stream raw URL strings (or lines from a .txt file) with lexical/redirect extraction."""

    def __init__(
        self,
        urls: Iterable[str] | str | Path,
        fetch_redirects: bool = False,
        timeout: float = 3.0,
    ):
        if isinstance(urls, (str, Path)):
            p = Path(urls)
            if p.exists():
                self.urls = [
                    line.strip()
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
            else:
                self.urls = [str(urls).strip()]
        else:
            self.urls = [str(u).strip() for u in urls if str(u).strip()]
        self.fetch_redirects = fetch_redirects
        self.timeout = timeout

    def __iter__(self) -> Iterator[dict]:
        for idx, url in enumerate(self.urls):
            feats = extract_url_features(
                url,
                fetch_redirects=self.fetch_redirects,
                timeout=self.timeout,
            )
            yield _make_event(
                feats,
                url=url,
                source="crawler",
                event_id=f"url-{idx}",
            )


class KafkaSource:
    """Consume URL or pre-extracted feature events from an Apache Kafka topic."""

    def __init__(
        self,
        bootstrap_servers: str | list[str] = "localhost:9092",
        topic: str = "phishing.urls",
        group_id: str = "phishing-dask-detector",
        max_events: int | None = None,
        poll_timeout_ms: int = 500,
        auto_offset_reset: str = "earliest",
        fetch_redirects: bool = False,
        crawler_timeout_s: float = 3.0,
        idle_exit_polls: int | None = None,
    ):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.max_events = max_events
        self.poll_timeout_ms = poll_timeout_ms
        self.auto_offset_reset = auto_offset_reset
        self.fetch_redirects = fetch_redirects
        self.crawler_timeout_s = crawler_timeout_s
        self.idle_exit_polls = idle_exit_polls

    def __iter__(self) -> Iterator[dict]:
        from kafka import KafkaConsumer  # lazy import so offline modes need no broker

        consumer = KafkaConsumer(
            self.topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.group_id,
            auto_offset_reset=self.auto_offset_reset,
            enable_auto_commit=True,
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        )
        emitted = 0
        empty_polls = 0
        try:
            while True:
                records_map = consumer.poll(timeout_ms=self.poll_timeout_ms)
                if not records_map:
                    empty_polls += 1
                    if self.idle_exit_polls is not None and empty_polls >= self.idle_exit_polls:
                        break
                    yield None  # heartbeat so pipeline flushes partial batches on max_wait_ms
                    continue
                empty_polls = 0
                for msgs in records_map.values():
                    for msg in msgs:
                        payload = msg.value if isinstance(msg.value, dict) else {}
                        url = payload.get("url")
                        feats = payload.get("features")
                        if feats is None and url is not None:
                            feats = extract_url_features(
                                url,
                                fetch_redirects=self.fetch_redirects,
                                timeout=self.crawler_timeout_s,
                            )
                        elif feats is None:
                            continue
                        yield _make_event(
                            feats,
                            url=url,
                            true_label=payload.get("true_label"),
                            source=f"kafka:{self.topic}",
                            event_id=payload.get("event_id") or f"kafka-{msg.partition}-{msg.offset}",
                            timestamp=payload.get("timestamp"),
                        )
                        emitted += 1
                        if self.max_events is not None and emitted >= self.max_events:
                            return
        finally:
            consumer.close()


def publish_to_kafka(
    bootstrap_servers: str | list[str],
    topic: str,
    events: Iterable[dict],
) -> int:
    """Publish normalized event dicts as JSON messages into an Apache Kafka topic."""
    from kafka import KafkaProducer

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda d: json.dumps(d).encode("utf-8"),
    )
    count = 0
    try:
        for ev in events:
            producer.send(topic, value=ev)
            count += 1
        producer.flush()
    finally:
        producer.close()
    return count
