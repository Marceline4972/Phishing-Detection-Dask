"""Alerting mechanisms with severity tiers, cooldown deduplication, and pluggable sinks."""
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
import hashlib
import json
import os
from pathlib import Path
import smtplib
import time
import uuid

import requests

from ..inference import classify_severity


@dataclass
class AlertEvent:
    alert_id: str
    timestamp: str
    event_id: str
    url: str | None
    probability: float
    severity: str
    threshold: float
    source: str
    dedup_key: str

    def to_dict(self) -> dict:
        return asdict(self)


class ConsoleAlertSink:
    """Print concise alert notifications to stdout."""

    def emit(self, alert: AlertEvent) -> None:
        target = alert.url or alert.event_id
        print(
            f"[ALERT:{alert.severity}] p={alert.probability:.4f} (thr={alert.threshold:.2f}) "
            f"target={target} source={alert.source}",
            flush=True,
        )


class JsonlAlertSink:
    """Append structured JSONL alert records to disk."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, alert: AlertEvent) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(alert.to_dict(), ensure_ascii=False) + "\n")


class WebhookAlertSink:
    """POST alert JSON payloads to an admin/Slack/Discord HTTP webhook."""

    def __init__(self, url: str, timeout: float = 3.0):
        self.url = url
        self.timeout = timeout

    def emit(self, alert: AlertEvent) -> None:
        resp = requests.post(self.url, json=alert.to_dict(), timeout=self.timeout)
        resp.raise_for_status()


class KafkaAlertSink:
    """Publish phishing alerts to an Apache Kafka alert topic."""

    def __init__(self, bootstrap_servers: str | list[str], topic: str = "phishing.alerts"):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._producer = None

    def _get_producer(self):
        if self._producer is None:
            from kafka import KafkaProducer

            self._producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda d: json.dumps(d).encode("utf-8"),
            )
        return self._producer

    def emit(self, alert: AlertEvent) -> None:
        self._get_producer().send(self.topic, value=alert.to_dict())

    def close(self) -> None:
        if self._producer is not None:
            self._producer.flush()
            self._producer.close()
            self._producer = None


class SmtpAlertSink:
    """Optional email alert sink configured via environment variables (dry-run safe)."""

    def __init__(
        self,
        smtp_host: str | None = None,
        smtp_port: int | None = None,
        username: str | None = None,
        password: str | None = None,
        to_addr: str | None = None,
        from_addr: str | None = None,
        dry_run: bool = True,
    ):
        self.smtp_host = smtp_host or os.getenv("ALERT_SMTP_HOST")
        self.smtp_port = int(smtp_port or os.getenv("ALERT_SMTP_PORT", "587"))
        self.username = username or os.getenv("ALERT_SMTP_USER")
        self.password = password or os.getenv("ALERT_SMTP_PASSWORD")
        self.to_addr = to_addr or os.getenv("ALERT_SMTP_TO")
        self.from_addr = from_addr or os.getenv("ALERT_SMTP_FROM", self.username or "alerts@localhost")
        self.dry_run = dry_run or not (self.smtp_host and self.to_addr)

    def emit(self, alert: AlertEvent) -> None:
        if self.dry_run:
            return
        msg = EmailMessage()
        msg["Subject"] = f"[{alert.severity}] Phishing detected ({alert.probability:.3f})"
        msg["From"] = self.from_addr
        msg["To"] = self.to_addr
        msg.set_content(json.dumps(alert.to_dict(), indent=2))
        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=5.0) as server:
            server.starttls()
            if self.username and self.password:
                server.login(self.username, self.password)
            server.send_message(msg)


def _feature_dedup_key(url: str | None, features: dict | None) -> str:
    if url:
        return f"url:{url.strip().lower()}"
    canonical = json.dumps(features or {}, sort_keys=True)
    digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]
    return f"feat:{digest}"


class AlertManager:
    """Classify alert severity, deduplicate within cooldown, and fan out to sinks."""

    def __init__(
        self,
        sinks: list | None = None,
        severity_thresholds: dict | None = None,
        alert_threshold: float = 0.52,
        cooldown_seconds: float = 60.0,
        recent_maxlen: int = 200,
    ):
        self.sinks = list(sinks or [])
        self.severity_thresholds = severity_thresholds or {"medium": 0.31, "high": 0.52, "critical": 0.85}
        self.alert_threshold = float(alert_threshold)
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_seen: dict[str, float] = {}
        self.alerts_emitted = 0
        self.alerts_suppressed = 0
        self.sink_errors = 0
        self.by_severity: dict[str, int] = {"MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        self.recent_alerts: deque[dict] = deque(maxlen=recent_maxlen)

    def evaluate(
        self,
        *,
        event_id: str,
        probability: float,
        url: str | None = None,
        features: dict | None = None,
        source: str = "stream",
        timestamp: str | None = None,
    ) -> AlertEvent | None:
        prob = float(probability)
        if prob < self.alert_threshold:
            return None

        severity = classify_severity(prob, self.severity_thresholds)
        if severity == "BENIGN":
            # Alert threshold is below medium tier; treat as MEDIUM.
            severity = "MEDIUM"

        dedup_key = _feature_dedup_key(url, features)
        now_mono = time.monotonic()
        last = self._last_seen.get(dedup_key)
        if self.cooldown_seconds > 0 and last is not None and (now_mono - last) < self.cooldown_seconds:
            self.alerts_suppressed += 1
            return None

        self._last_seen[dedup_key] = now_mono
        alert = AlertEvent(
            alert_id=uuid.uuid4().hex[:12],
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
            event_id=event_id,
            url=url,
            probability=round(prob, 6),
            severity=severity,
            threshold=self.alert_threshold,
            source=source,
            dedup_key=dedup_key,
        )
        for sink in self.sinks:
            try:
                sink.emit(alert)
            except Exception:
                self.sink_errors += 1
        self.alerts_emitted += 1
        self.by_severity[severity] = self.by_severity.get(severity, 0) + 1
        self.recent_alerts.append(alert.to_dict())
        return alert

    def close(self) -> None:
        for sink in self.sinks:
            close_fn = getattr(sink, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    self.sink_errors += 1

    def stats(self) -> dict:
        return {
            "alerts_emitted": self.alerts_emitted,
            "alerts_suppressed": self.alerts_suppressed,
            "by_severity": dict(self.by_severity),
            "sink_errors": self.sink_errors,
            "alert_threshold": self.alert_threshold,
            "cooldown_seconds": self.cooldown_seconds,
        }


def build_default_alert_manager(
    cfg: dict,
    alert_threshold: float,
    *,
    console: bool | None = None,
    webhook_url: str | None = None,
    kafka_sink: KafkaAlertSink | None = None,
    log_path: str | Path | None = None,
) -> AlertManager:
    """Build an AlertManager from config.yaml streaming.alerts settings."""
    scfg = cfg.get("streaming", {})
    acfg = scfg.get("alerts", {})
    root = cfg["paths"]["models_dir"].parent

    use_console = acfg.get("console", True) if console is None else console
    hook = webhook_url if webhook_url is not None else acfg.get("webhook_url")
    resolved_log = Path(log_path) if log_path is not None else root / acfg.get("log_path", "reports/streaming/alerts.jsonl")

    sinks: list = [JsonlAlertSink(resolved_log)]
    if use_console:
        sinks.append(ConsoleAlertSink())
    if hook:
        sinks.append(WebhookAlertSink(hook))
    if kafka_sink is not None:
        sinks.append(kafka_sink)

    return AlertManager(
        sinks=sinks,
        severity_thresholds=acfg.get("severity_thresholds"),
        alert_threshold=alert_threshold,
        cooldown_seconds=float(acfg.get("cooldown_seconds", 60.0)),
    )
