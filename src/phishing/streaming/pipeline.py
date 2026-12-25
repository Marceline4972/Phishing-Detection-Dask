"""Dask Distributed micro-batch streaming detection pipeline (Task 5)."""
from collections import deque
from collections.abc import Iterable
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data import dask_client
from ..inference import load_bundle, resolve_threshold, score_batch
from ..metrics import compute_metrics
from .alerts import AlertManager, build_default_alert_manager


def _plot_stream_monitoring(cfg: dict, summary: dict, batch_timeline: list[dict]) -> Path:
    """Save a 3-panel monitoring chart for batch latency, alert severity, and dedup."""
    fig_dir = cfg["paths"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "stream_01_monitoring_and_alerts.png"

    batches = [b["batch"] for b in batch_timeline]
    lats = [b["latency_ms"] for b in batch_timeline]
    lat_s = summary["batch_latency_ms"]
    ast = summary["alert_stats"]
    sev = ast.get("by_severity", {})

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    # Panel 1: per-batch latency timeline
    ax[0].plot(batches, lats, "o-", color="#2b8cbe", markersize=4, label="Batch latency")
    ax[0].axhline(lat_s["p50"], color="#41ab5d", ls="--", lw=1.2, label=f"p50 = {lat_s['p50']:.1f} ms")
    ax[0].axhline(lat_s["p95"], color="#e34a33", ls=":", lw=1.3, label=f"p95 = {lat_s['p95']:.1f} ms")
    ax[0].set(xlabel="Micro-batch #", ylabel="Latency (ms)", title="Streaming Batch Latency")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    # Panel 2: alert counts by severity tier
    sev_names = ["MEDIUM", "HIGH", "CRITICAL"]
    sev_vals = [int(sev.get(k, 0)) for k in sev_names]
    sev_colors = ["#feb24c", "#fd8d3c", "#e31a1c"]
    bars = ax[1].bar(sev_names, sev_vals, color=sev_colors)
    for b, v in zip(bars, sev_vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + max(1, max(sev_vals) * 0.02), f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax[1].set(ylabel="Alerts emitted", title="Alerts by Severity Tier")
    ax[1].set_ylim(0, max(10, max(sev_vals) * 1.18))
    ax[1].grid(axis="y", alpha=0.3)

    # Panel 3: emitted vs cooldown-suppressed alerts
    dedup_labels = ["Emitted", "Suppressed\n(cooldown)"]
    dedup_vals = [int(ast.get("alerts_emitted", 0)), int(ast.get("alerts_suppressed", 0))]
    bars2 = ax[2].bar(dedup_labels, dedup_vals, color=["#2b8cbe", "#9e9ac8"])
    for b, v in zip(bars2, dedup_vals):
        ax[2].text(b.get_x() + b.get_width() / 2, v + max(1, max(dedup_vals) * 0.02), f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax[2].set(ylabel="Count", title="Alert Storm Prevention (Deduplication)")
    ax[2].set_ylim(0, max(10, max(dedup_vals) * 1.18))
    ax[2].grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"Real-Time Streaming Monitor: {summary['events_processed']:,} events | "
        f"{summary['throughput_eps']:,.0f} events/s | thr={summary['threshold']:.2f}",
        y=0.99,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _score_worker(batch_df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Pure worker function invoked on Dask workers with a broadcasted model bundle."""
    return score_batch(batch_df, bundle, use_inplace=True)


class RealtimePhishingPipeline:
    """Near real-time micro-batch phishing detector running on Dask Distributed."""

    def __init__(
        self,
        cfg: dict,
        client=None,
        alert_manager: AlertManager | None = None,
        model_path: str | Path | None = None,
    ):
        self.cfg = cfg
        self.scfg = cfg.get("streaming", {})
        root = cfg["paths"]["models_dir"].parent
        mpath = Path(model_path) if model_path is not None else root / self.scfg.get(
            "model_path", "models/best_model.joblib"
        )
        self.bundle = load_bundle(mpath)
        self.client = client
        self.alert_manager = alert_manager

    def _run_with_client(
        self,
        client,
        source: Iterable[dict],
        *,
        batch_size: int,
        max_wait_ms: float,
        max_in_flight: int,
        threshold: float,
        alert_manager: AlertManager,
        write_summary: bool,
    ) -> dict:
        bundle_future = client.scatter(self.bundle, broadcast=True)

        in_flight: deque[tuple] = deque()
        latencies_ms: list[float] = []
        batch_timeline: list[dict] = []
        y_true_all: list[int] = []
        y_prob_all: list[float] = []
        events_processed = 0
        batches_processed = 0
        flagged_total = 0

        def _drain_one():
            nonlocal events_processed, batches_processed, flagged_total
            fut, meta_events, t_submit = in_flight.popleft()
            probs = fut.result()
            lat_ms = (time.perf_counter() - t_submit) * 1000.0
            latencies_ms.append(lat_ms)
            batches_processed += 1
            batch_flagged = 0

            for ev, prob in zip(meta_events, probs):
                p = float(prob)
                events_processed += 1
                if ev.get("true_label") is not None:
                    y_true_all.append(int(ev["true_label"]))
                    y_prob_all.append(p)
                if p >= threshold:
                    flagged_total += 1
                    batch_flagged += 1
                    alert_manager.evaluate(
                        event_id=ev["event_id"],
                        probability=p,
                        url=ev.get("url"),
                        features=ev.get("features"),
                        source=ev.get("source", "stream"),
                        timestamp=ev.get("timestamp"),
                    )
            batch_timeline.append({
                "batch": batches_processed,
                "latency_ms": round(lat_ms, 2),
                "flagged": batch_flagged,
                "emitted_cum": int(alert_manager.alerts_emitted),
                "suppressed_cum": int(alert_manager.alerts_suppressed),
            })

        def _submit_batch(buf: list[dict]):
            if not buf:
                return
            batch_df = pd.DataFrame([ev["features"] for ev in buf])
            t_submit = time.perf_counter()
            fut = client.submit(_score_worker, batch_df, bundle_future, pure=False)
            in_flight.append((fut, buf, t_submit))
            while len(in_flight) >= max_in_flight:
                _drain_one()

        t_start = time.perf_counter()
        buffer: list[dict] = []
        batch_open_t = time.perf_counter()
        max_wait_s = max_wait_ms / 1000.0

        for ev in source:
            if ev is None:
                # Idle heartbeat tick: flush partial batch if max_wait_ms elapsed and drain completed work
                if buffer and (time.perf_counter() - batch_open_t) >= max_wait_s:
                    _submit_batch(buffer)
                    buffer = []
                while in_flight and in_flight[0][0].done():
                    _drain_one()
                continue
            if not buffer:
                batch_open_t = time.perf_counter()
            buffer.append(ev)
            if len(buffer) >= batch_size or (time.perf_counter() - batch_open_t) >= max_wait_s:
                _submit_batch(buffer)
                buffer = []

        if buffer:
            _submit_batch(buffer)
        while in_flight:
            _drain_one()

        elapsed = max(time.perf_counter() - t_start, 1e-9)
        summary = {
            "model_name": self.bundle.get("model_name"),
            "feature_set": self.bundle.get("feature_set"),
            "pipeline_version": self.bundle.get("pipeline_version"),
            "threshold": round(float(threshold), 4),
            "batch_size": int(batch_size),
            "max_wait_ms": float(max_wait_ms),
            "max_in_flight": int(max_in_flight),
            "events_processed": int(events_processed),
            "batches_processed": int(batches_processed),
            "flagged_events": int(flagged_total),
            "flagged_ratio": round(float(flagged_total / max(events_processed, 1)), 4),
            "elapsed_seconds": round(float(elapsed), 4),
            "throughput_eps": round(float(events_processed / elapsed), 2),
            "batch_latency_ms": {
                "mean": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
                "p50": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
                "p95": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
                "p99": round(float(np.percentile(latencies_ms, 99)), 2) if latencies_ms else 0.0,
            },
            "alert_stats": alert_manager.stats(),
        }

        if y_true_all and len(set(y_true_all)) >= 2:
            m = compute_metrics(y_true_all, y_prob_all, thr=threshold)
            summary["live_metrics"] = {
                k: round(float(v), 4) if isinstance(v, float) else v
                for k, v in m.items()
            }

        if write_summary:
            if batches_processed > 0:
                plot_path = _plot_stream_monitoring(self.cfg, summary, batch_timeline)
                summary["plot_path"] = str(plot_path.relative_to(self.cfg["paths"]["models_dir"].parent)).replace("\\", "/")
            root = self.cfg["paths"]["models_dir"].parent
            rel = self.scfg.get("alerts", {}).get("summary_path", "reports/streaming/stream_run_summary.json")
            out_path = root / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return summary

    def run(
        self,
        source: Iterable[dict],
        *,
        batch_size: int | None = None,
        max_wait_ms: float | None = None,
        max_in_flight: int | None = None,
        operating_point: str | float | None = None,
        write_summary: bool = True,
    ) -> dict:
        bs = int(batch_size or self.scfg.get("batch_size", 256))
        mw = float(max_wait_ms or self.scfg.get("max_wait_ms", 250))
        mif = int(max_in_flight or self.scfg.get("max_in_flight", 8))
        op = operating_point if operating_point is not None else self.scfg.get("operating_point", "max_f1_oof")
        threshold = resolve_threshold(self.bundle, op)

        owns_am = self.alert_manager is None
        am = self.alert_manager or build_default_alert_manager(self.cfg, threshold)
        try:
            if self.client is not None:
                return self._run_with_client(
                    self.client,
                    source,
                    batch_size=bs,
                    max_wait_ms=mw,
                    max_in_flight=mif,
                    threshold=threshold,
                    alert_manager=am,
                    write_summary=write_summary,
                )
            with dask_client(self.cfg) as client:
                return self._run_with_client(
                    client,
                    source,
                    batch_size=bs,
                    max_wait_ms=mw,
                    max_in_flight=mif,
                    threshold=threshold,
                    alert_manager=am,
                    write_summary=write_summary,
                )
        finally:
            if owns_am:
                am.close()
