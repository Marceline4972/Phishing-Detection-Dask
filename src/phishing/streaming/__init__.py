"""Real-time phishing detection streaming pipeline components (Task 5)."""
from .alerts import (
    AlertEvent,
    AlertManager,
    ConsoleAlertSink,
    JsonlAlertSink,
    KafkaAlertSink,
    SmtpAlertSink,
    WebhookAlertSink,
)
from .pipeline import RealtimePhishingPipeline
from .sources import FileReplaySource, KafkaSource, URLCrawlerSource, publish_to_kafka
from .url_extractor import extract_url_features, extract_urls_batch

__all__ = [
    "AlertEvent",
    "AlertManager",
    "ConsoleAlertSink",
    "FileReplaySource",
    "JsonlAlertSink",
    "KafkaAlertSink",
    "KafkaSource",
    "RealtimePhishingPipeline",
    "SmtpAlertSink",
    "URLCrawlerSource",
    "WebhookAlertSink",
    "extract_url_features",
    "extract_urls_batch",
    "publish_to_kafka",
]
