"""FastAPI REST service for real-time phishing detection, alerts, and Prometheus metrics."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse, RedirectResponse
import numpy as np
import pandas as pd
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, model_validator

from ..config import load_config
from ..features import RAW_COLS
from ..inference import classify_severity, load_bundle, resolve_threshold, score_batch
from ..streaming.alerts import KafkaAlertSink, build_default_alert_manager
from ..streaming.url_extractor import extract_url_features


class PredictRequest(BaseModel):
    url: str | None = Field(default=None, description="Raw URL string to analyze")
    features: dict[str, float] | None = Field(default=None, description="Pre-extracted 19 RAW_COLS dict")
    fetch_redirects: bool = Field(default=False, description="Probe HTTP redirects via HEAD when url is given")
    operating_point: str | float | None = Field(default=None, description="Threshold preset name or float")

    @model_validator(mode="after")
    def _require_input(self):
        if not self.url and not self.features:
            raise ValueError("Provide at least one of 'url' or 'features'.")
        return self


class PredictResponse(BaseModel):
    event_id: str
    url: str | None
    probability: float
    is_phishing: bool
    severity: str
    threshold: float
    alert_emitted: bool
    latency_ms: float
    backend: str


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1)
    operating_point: str | float | None = None


class BatchPredictResponse(BaseModel):
    count: int
    flagged_count: int
    threshold: float
    backend: str
    elapsed_ms: float
    predictions: list[PredictResponse]


def _score_chunk_worker(chunk_df: pd.DataFrame, bundle: dict) -> np.ndarray:
    return score_batch(chunk_df, bundle, use_inplace=True, use_fast_features=True)


def create_app(
    cfg: dict | None = None,
    *,
    alert_log_path: str | Path | None = None,
    dask_scheduler: str | None = None,
    kafka_bootstrap: str | None = None,
) -> FastAPI:
    """Application factory so tests and Uvicorn share clean isolated state."""
    cfg = cfg or load_config()
    dcfg = cfg.get("deployment", {})
    scfg = cfg.get("streaming", {})
    acfg = scfg.get("alerts", {})
    root = cfg["paths"]["models_dir"].parent

    model_path = root / scfg.get("model_path", "models/best_model.joblib")
    default_op = dcfg.get("default_operating_point", scfg.get("operating_point", "max_f1_oof"))
    max_batch_size = int(dcfg.get("max_batch_size", 10000))
    dask_batch_thr = int(dcfg.get("dask_batch_threshold", 256))
    severity_thresholds = acfg.get("severity_thresholds", {"medium": 0.31, "high": 0.52, "critical": 0.85})
    scheduler_addr = dask_scheduler if dask_scheduler is not None else (
        os.getenv("DASK_SCHEDULER_ADDRESS") or dcfg.get("dask_scheduler")
    )
    kafka_addr = kafka_bootstrap if kafka_bootstrap is not None else os.getenv("KAFKA_BOOTSTRAP_SERVERS")
    kafka_alert_topic = scfg.get("kafka", {}).get("alert_topic", "phishing.alerts")
    crawler_timeout = float(scfg.get("crawler_timeout_s", 3.0))

    registry = CollectorRegistry()
    req_counter = Counter("phishing_requests_total", "Total API prediction requests", ["endpoint"], registry=registry)
    pred_counter = Counter(
        "phishing_predictions_total", "Predictions by label and severity", ["label", "severity"], registry=registry
    )
    latency_hist = Histogram(
        "phishing_inference_latency_seconds", "Inference latency seconds", ["endpoint", "backend"], registry=registry
    )

    state: dict = {"started_at": time.time()}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bundle = load_bundle(model_path)
        default_thr = resolve_threshold(bundle, default_op)
        kafka_sink = KafkaAlertSink(kafka_addr, topic=kafka_alert_topic) if kafka_addr else None
        alert_manager = build_default_alert_manager(
            cfg,
            default_thr,
            console=False,
            kafka_sink=kafka_sink,
            log_path=alert_log_path,
        )
        client = None
        bundle_future = None
        if scheduler_addr:
            from dask.distributed import Client

            client = Client(scheduler_addr)
            bundle_future = client.scatter(bundle, broadcast=True)

        state.update({
            "bundle": bundle,
            "default_threshold": default_thr,
            "alert_manager": alert_manager,
            "client": client,
            "bundle_future": bundle_future,
            "started_at": time.time(),
        })
        try:
            yield
        finally:
            alert_manager.close()
            if client is not None:
                client.close()

    app = FastAPI(
        title="Phishing Detection API (Dask + XGBoost)",
        version=str(cfg.get("pipeline_version", "v2_refined")),
        description="Real-time phishing URL classification, alerting, and Prometheus monitoring.",
        lifespan=lifespan,
    )

    def _item_to_raw_dict(item: PredictRequest) -> dict:
        if item.features is not None:
            return {col: float(item.features.get(col, -1 if col == "n_redirection" else 0)) for col in RAW_COLS}
        return extract_url_features(
            item.url or "",
            fetch_redirects=item.fetch_redirects,
            timeout=crawler_timeout,
        )

    @app.get("/health")
    def health():
        bundle = state["bundle"]
        client = state["client"]
        dask_connected = client is not None
        worker_count = 0
        if client is not None:
            try:
                worker_count = len(client.scheduler_info().get("workers", {}))
            except Exception:
                dask_connected = False
        return {
            "status": "ok",
            "model_name": bundle.get("model_name"),
            "feature_set": bundle.get("feature_set"),
            "pipeline_version": bundle.get("pipeline_version"),
            "default_operating_point": default_op,
            "default_threshold": state["default_threshold"],
            "thresholds": bundle.get("thresholds", {}),
            "dask_connected": dask_connected,
            "dask_workers": worker_count,
            "uptime_seconds": round(time.time() - state["started_at"], 2),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        t0 = time.perf_counter()
        bundle = state["bundle"]
        thr = resolve_threshold(bundle, req.operating_point) if req.operating_point is not None else state["default_threshold"]
        raw_feats = _item_to_raw_dict(req)
        df = pd.DataFrame([raw_feats])
        prob = float(score_batch(df, bundle, use_inplace=True, use_fast_features=True)[0])
        is_phish = prob >= thr
        severity = classify_severity(prob, severity_thresholds)
        event_id = uuid.uuid4().hex[:12]

        alert_emitted = False
        if is_phish:
            alert = state["alert_manager"].evaluate(
                event_id=event_id,
                probability=prob,
                url=req.url,
                features=raw_feats,
                source="api:/predict",
            )
            alert_emitted = alert is not None

        elapsed_s = time.perf_counter() - t0
        req_counter.labels(endpoint="/predict").inc()
        pred_counter.labels(label="phishing" if is_phish else "legitimate", severity=severity).inc()
        latency_hist.labels(endpoint="/predict", backend="local").observe(elapsed_s)

        return PredictResponse(
            event_id=event_id,
            url=req.url,
            probability=round(prob, 6),
            is_phishing=is_phish,
            severity=severity,
            threshold=thr,
            alert_emitted=alert_emitted,
            latency_ms=round(elapsed_s * 1000.0, 3),
            backend="local",
        )

    @app.post("/predict_batch", response_model=BatchPredictResponse)
    def predict_batch(req: BatchPredictRequest):
        if len(req.items) > max_batch_size:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size {len(req.items)} exceeds max_batch_size={max_batch_size}",
            )
        t0 = time.perf_counter()
        bundle = state["bundle"]
        thr = resolve_threshold(bundle, req.operating_point) if req.operating_point is not None else state["default_threshold"]
        raw_list = [_item_to_raw_dict(item) for item in req.items]
        df = pd.DataFrame(raw_list)

        client = state["client"]
        bundle_future = state["bundle_future"]
        if client is not None and bundle_future is not None and len(df) >= dask_batch_thr:
            backend = "dask"
            n_workers = max(1, len(client.scheduler_info().get("workers", {})))
            slices = [idx for idx in np.array_split(np.arange(len(df)), n_workers) if len(idx) > 0]
            futs = [
                client.submit(_score_chunk_worker, df.iloc[idx].reset_index(drop=True), bundle_future, pure=False)
                for idx in slices
            ]
            probs = np.concatenate(client.gather(futs))
        else:
            backend = "local"
            probs = score_batch(df, bundle, use_inplace=True, use_fast_features=True)

        elapsed_s = time.perf_counter() - t0
        per_item_ms = round((elapsed_s * 1000.0) / max(len(probs), 1), 3)
        preds: list[PredictResponse] = []
        flagged = 0
        for item, raw_feats, p_val in zip(req.items, raw_list, probs):
            p = float(p_val)
            is_phish = p >= thr
            severity = classify_severity(p, severity_thresholds)
            event_id = uuid.uuid4().hex[:12]
            alert_emitted = False
            if is_phish:
                flagged += 1
                alert = state["alert_manager"].evaluate(
                    event_id=event_id,
                    probability=p,
                    url=item.url,
                    features=raw_feats,
                    source="api:/predict_batch",
                )
                alert_emitted = alert is not None
            pred_counter.labels(label="phishing" if is_phish else "legitimate", severity=severity).inc()
            preds.append(PredictResponse(
                event_id=event_id,
                url=item.url,
                probability=round(p, 6),
                is_phishing=is_phish,
                severity=severity,
                threshold=thr,
                alert_emitted=alert_emitted,
                latency_ms=per_item_ms,
                backend=backend,
            ))

        req_counter.labels(endpoint="/predict_batch").inc()
        latency_hist.labels(endpoint="/predict_batch", backend=backend).observe(elapsed_s)

        return BatchPredictResponse(
            count=len(preds),
            flagged_count=flagged,
            threshold=thr,
            backend=backend,
            elapsed_ms=round(elapsed_s * 1000.0, 3),
            predictions=preds,
        )

    @app.get("/alerts")
    def alerts(limit: int = Query(default=50, ge=1, le=500)):
        am = state["alert_manager"]
        recent = list(am.recent_alerts)[-limit:][::-1]
        return {"stats": am.stats(), "alerts": recent}

    @app.get("/metrics")
    def metrics():
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/dashboard")

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return HTMLResponse(content=_DASHBOARD_HTML)

    return app


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Phishing Detection — Real-Time Monitoring Dashboard</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --blue: #38bdf8; --green: #4ade80; --amber: #fbbf24;
    --orange: #fb923c; --red: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  h1 { margin: 0; font-size: 1.25rem; }
  .pill { font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; background: #0f2a3d; color: var(--blue); border: 1px solid #1d4ed8; }
  main { padding: 20px 24px; max-width: 1280px; margin: 0 auto; display: grid; gap: 18px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 1.55rem; font-weight: 700; margin-top: 4px; }
  .row-2 { display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .row-2 { grid-template-columns: 1fr; } }
  .bar-track { height: 22px; background: #0f172a; border-radius: 6px; overflow: hidden; display: flex; margin: 12px 0 8px; }
  .bar-seg { height: 100%; transition: width 0.3s ease; }
  .legend { display: flex; gap: 16px; font-size: 0.85rem; color: var(--muted); flex-wrap: wrap; }
  form { display: flex; gap: 8px; margin-top: 10px; }
  input[type="text"] { flex: 1; padding: 9px 12px; border-radius: 6px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 0.92rem; }
  button { padding: 9px 16px; border-radius: 6px; border: none; background: #0284c7; color: #fff; font-weight: 600; cursor: pointer; }
  button:hover { background: #0369a1; }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .btn-sec { padding: 5px 10px; font-size: 0.78rem; font-weight: 600; background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; cursor: pointer; }
  .btn-sec:hover { border-color: var(--blue); color: var(--blue); background: #0f2a3d; }
  .btn-phish:hover { border-color: var(--red); color: var(--red); background: rgba(248,113,113,0.12); }
  .btn-benign:hover { border-color: var(--green); color: var(--green); background: rgba(74,222,128,0.12); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; }
  .sev-CRITICAL { background: rgba(248,113,113,0.18); color: var(--red); }
  .sev-HIGH { background: rgba(251,146,60,0.18); color: var(--orange); }
  .sev-MEDIUM { background: rgba(251,191,36,0.18); color: var(--amber); }
  .sev-BENIGN { background: rgba(74,222,128,0.16); color: var(--green); }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); word-break: break-all; }
  th { color: var(--muted); font-weight: 600; }
  .muted { color: var(--muted); font-size: 0.82rem; }
  #test-result { margin-top: 10px; font-size: 0.9rem; }
</style>
</head>
<body>
<header>
  <h1>Phishing Detection — Real-Time Monitoring Dashboard</h1>
  <div>
    <span class="pill" id="status-pill">Connecting...</span>
    <a class="pill" href="/docs" style="text-decoration:none;margin-left:6px;">API Docs</a>
    <a class="pill" href="/metrics" style="text-decoration:none;margin-left:6px;">Prometheus</a>
  </div>
</header>
<main>
  <section class="kpis">
    <div class="card"><div class="kpi-label">Model / Features</div><div class="kpi-val" id="kpi-model" style="font-size:1.05rem;">—</div></div>
    <div class="card"><div class="kpi-label">Dask Cluster</div><div class="kpi-val" id="kpi-dask" style="font-size:1.05rem;">—</div></div>
    <div class="card"><div class="kpi-label">Threshold</div><div class="kpi-val" id="kpi-thr">—</div></div>
    <div class="card"><div class="kpi-label">Alerts Emitted</div><div class="kpi-val" id="kpi-emitted" style="color:var(--red);">0</div></div>
    <div class="card"><div class="kpi-label">Suppressed (Dedup)</div><div class="kpi-val" id="kpi-supp" style="color:var(--amber);">0</div></div>
    <div class="card"><div class="kpi-label">Uptime</div><div class="kpi-val" id="kpi-uptime">—</div></div>
  </section>

  <section class="row-2">
    <div class="card">
      <div class="kpi-label">Severity Breakdown</div>
      <div class="bar-track">
        <div class="bar-seg" id="bar-crit" style="background:var(--red);width:0%"></div>
        <div class="bar-seg" id="bar-high" style="background:var(--orange);width:0%"></div>
        <div class="bar-seg" id="bar-med" style="background:var(--amber);width:0%"></div>
      </div>
      <div class="legend">
        <span>CRITICAL: <strong id="cnt-crit">0</strong></span>
        <span>HIGH: <strong id="cnt-high">0</strong></span>
        <span>MEDIUM: <strong id="cnt-med">0</strong></span>
        <span>Sink errors: <strong id="cnt-err">0</strong></span>
      </div>
    </div>
    <div class="card">
      <div class="kpi-label">Test URL Live (POST /predict)</div>
      <form id="url-form">
        <input type="text" id="url-input" placeholder="http://login-verify.example.com/auth?id=1" required />
        <button type="submit">Check</button>
      </form>
      <div class="btn-row">
        <button type="button" class="btn-sec btn-phish" id="btn-sample-phish">Sample Phishing</button>
        <button type="button" class="btn-sec btn-benign" id="btn-sample-benign">Sample Benign</button>
        <button type="button" class="btn-sec" id="btn-sample-batch">Run Mixed Batch (6 URLs)</button>
      </div>
      <div id="test-result" class="muted">Enter a URL or click an example button to classify in real time.</div>
    </div>
  </section>

  <section class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <div class="kpi-label">Recent Phishing Alerts (auto-refresh 3s)</div>
      <span class="muted" id="last-refresh">Never refreshed</span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Time (UTC)</th><th>Severity</th><th>Probability</th><th>Target / URL</th><th>Source</th></tr>
        </thead>
        <tbody id="alerts-body">
          <tr><td colspan="5" class="muted">No alerts recorded yet.</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</main>
<script>
async function refresh() {
  try {
    const [hr, ar] = await Promise.all([fetch('/health'), fetch('/alerts?limit=50')]);
    const h = await hr.json();
    const a = await ar.json();
    document.getElementById('status-pill').textContent = h.status === 'ok' ? 'LIVE · ' + h.pipeline_version : 'DEGRADED';
    document.getElementById('kpi-model').textContent = h.model_name + ' / ' + h.feature_set;
    document.getElementById('kpi-dask').textContent = h.dask_connected ? (h.dask_workers + ' workers') : 'local fast-path';
    document.getElementById('kpi-thr').textContent = Number(h.default_threshold).toFixed(2);
    document.getElementById('kpi-uptime').textContent = Math.round(h.uptime_seconds) + 's';

    const st = a.stats || {};
    const sev = st.by_severity || {};
    const c = sev.CRITICAL || 0, hi = sev.HIGH || 0, m = sev.MEDIUM || 0;
    const total = Math.max(1, c + hi + m);
    document.getElementById('kpi-emitted').textContent = st.alerts_emitted || 0;
    document.getElementById('kpi-supp').textContent = st.alerts_suppressed || 0;
    document.getElementById('cnt-crit').textContent = c;
    document.getElementById('cnt-high').textContent = hi;
    document.getElementById('cnt-med').textContent = m;
    document.getElementById('cnt-err').textContent = st.sink_errors || 0;
    document.getElementById('bar-crit').style.width = (c / total * 100) + '%';
    document.getElementById('bar-high').style.width = (hi / total * 100) + '%';
    document.getElementById('bar-med').style.width = (m / total * 100) + '%';

    const tbody = document.getElementById('alerts-body');
    if (!a.alerts || a.alerts.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">No alerts recorded yet.</td></tr>';
    } else {
      tbody.innerHTML = a.alerts.map(ev => {
        const ts = (ev.timestamp || '').replace('T', ' ').slice(0, 19);
        const tgt = ev.url || ev.event_id;
        return `<tr><td>${ts}</td><td><span class="badge sev-${ev.severity}">${ev.severity}</span></td>` +
               `<td>${Number(ev.probability).toFixed(4)}</td><td>${tgt}</td><td>${ev.source}</td></tr>`;
      }).join('');
    }
    document.getElementById('last-refresh').textContent = 'Updated ' + new Date().toLocaleTimeString();
  } catch (err) {
    document.getElementById('status-pill').textContent = 'OFFLINE';
  }
}

const SAMPLE_PHISHING = [
  'http://login-secure.paypal.verify-account-now.com/auth/update?id=991&token=abc@evil%20',
  'http://192.168.1.10/bank-security-check/confirm_password.php?user=admin&session=12345',
  'http://account-verify.microsoft-support-login.xyz/signin/reset?redirect=true&ref=mail',
  'http://free-prize-winner.claim-now-bonus.click/win/index.html?id=77&email=user@test.com',
  'http://secure-update.appleid-billing-alert.top/verify/card_info?next=confirm&code=882',
];
const SAMPLE_BENIGN = [
  'https://www.google.com',
  'https://github.com',
  'https://www.apple.com',
  'https://docs.python.org/3/',
  'https://www.wikipedia.org',
];
let phishIdx = 0, benignIdx = 0;

async function scoreSingleUrl(url) {
  const box = document.getElementById('test-result');
  box.textContent = 'Scoring...';
  try {
    const r = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({url})
    });
    const d = await r.json();
    box.innerHTML = `<span class="badge sev-${d.severity}">${d.severity}</span> ` +
      `Probability: <strong>${Number(d.probability).toFixed(4)}</strong> (thr ${Number(d.threshold).toFixed(2)}) ` +
      `· ${Number(d.latency_ms).toFixed(2)} ms`;
    refresh();
  } catch (err) {
    box.textContent = 'Request failed: ' + err;
  }
}

document.getElementById('url-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const url = document.getElementById('url-input').value.trim();
  if (url) scoreSingleUrl(url);
});

document.getElementById('btn-sample-phish').addEventListener('click', () => {
  const url = SAMPLE_PHISHING[phishIdx++ % SAMPLE_PHISHING.length];
  document.getElementById('url-input').value = url;
  scoreSingleUrl(url);
});

document.getElementById('btn-sample-benign').addEventListener('click', () => {
  const url = SAMPLE_BENIGN[benignIdx++ % SAMPLE_BENIGN.length];
  document.getElementById('url-input').value = url;
  scoreSingleUrl(url);
});

document.getElementById('btn-sample-batch').addEventListener('click', async () => {
  const box = document.getElementById('test-result');
  box.textContent = 'Scoring mixed batch of 6 URLs...';
  const urls = [...SAMPLE_BENIGN.slice(0, 3), ...SAMPLE_PHISHING.slice(0, 3)];
  try {
    const r = await fetch('/predict_batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({items: urls.map(url => ({url}))})
    });
    const d = await r.json();
    box.innerHTML = `Batch done (<strong>${d.backend}</strong>): <strong>${d.flagged_count}/${d.count}</strong> flagged · ` +
      `${Number(d.elapsed_ms).toFixed(2)} ms total.`;
    refresh();
  } catch (err) {
    box.textContent = 'Batch request failed: ' + err;
  }
});

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""
