# Phishing Web Page Detection with Dask

Big Data Analytics course project (topic #8). Complete end-to-end phishing detection system covering **Tasks 1–7**: EDA, feature engineering, distributed modeling & tuning, leak-free evaluation, real-time streaming detection with Apache Kafka & alerting, performance optimization & scaling benchmarks, and containerized FastAPI deployment.

Dataset: [Web Page Phishing Dataset](https://www.kaggle.com/datasets/danielfernandon/web-page-phishing-dataset) (`data/raw/web-page-phishing.csv`, 100,077 rows, 19 URL character-count features + binary `phishing` label).

---

## Project Layout
```text
config/config.yaml                    Central configuration (paths, cluster, tuning, streaming, optimization, deployment)
data/
  raw/web-page-phishing.csv           Raw Kaggle dataset (100,077 rows)
  processed/                          train/test Parquet (git-ignored), feature_sets.json, scaler.joblib, split_fingerprint.json
src/phishing/
  config.py                           YAML config loader & directory initialization
  data.py                             Dask LocalCluster/Client, memory-spill & quiet logging, group_id, group-wise split
  eda.py                              Task 1 — Batched Dask EDA, per-class duplicates, outlier profile, 6 plots
  features.py                         Task 2 — Dask / pandas / pure-NumPy float32 features, lossless int16 downcasting
  pipeline.py                         Task 1–2 — Group split, StandardScaler, redundancy-aware MI selection
  modeling.py                         Task 3 — LR (Pipeline), DT, RF (joblib-Dask), DaskXGBClassifier + group-CV tuning
  metrics.py, evaluation.py           Task 4 — Leak-free 5-fold CV, calibration ablation, error decomposition, paired t-tests
  inference.py                        Shared worker-safe scoring (fast NumPy float32 + XGBoost inplace_predict), severity tiers
  streaming/
    url_extractor.py                  Raw URL string -> 19 RAW_COLS (+ optional live HTTP HEAD redirect probe)
    sources.py                        FileReplaySource, URLCrawlerSource, KafkaSource, publish_to_kafka
    alerts.py                         AlertManager (severity tiers, cooldown dedup) + Console/JSONL/Webhook/Kafka/SMTP sinks
    pipeline.py                       Dask Distributed micro-batch streamer with backpressure + monitoring chart
  optimization/
    benchmark.py                      Task 6 — Scale, partition, topology, inference path, batch-size & memory benchmarks
  api/
    app.py                            Task 7 — FastAPI service (/health, /predict, /predict_batch, /alerts, /metrics, /dashboard)
scripts/
  01_eda.py                           Task 1: EDA
  02_preprocess_features.py           Task 1–2: split, feature engineering, scaling, selection
  03_train_models.py                  Task 3: group-CV hyperparameter tuning + 12 models
  04_evaluate.py                      Task 4: leak-free 5-fold CV, calibration, errors, importance (CV cached)
  run_all.py                          Run Tasks 1–4 end-to-end on one Dask cluster
  05_run_streaming.py                 Task 5: replay / urls / kafka / produce-kafka streaming CLI
  06_benchmark_optimization.py        Task 6: run optimization & scaling benchmarks (opt_01..04.png)
  07_serve_api.py                     Task 7: launch local FastAPI + live monitoring dashboard
docker/
  Dockerfile                          Shared Python image for Dask, API, and Kafka streamer
  docker-compose.yml                  Full stack: dask-scheduler, dask-worker (x2), apache/kafka (KRaft), phishing-api, phishing-streamer
notebooks/
  build_notebook.py                   Generates notebooks/phishing_dask.ipynb
  phishing_dask.ipynb                 Full walkthrough covering Tasks 1–6
reports/
  summary.md                          Auto-generated Tasks 1–4 results summary
  figures/                            19 PNGs: eda_01..06, eval_01..08, stream_01, opt_01..04
  metrics/                            CSVs, JSONs, and CV cache (cv_cache/)
  streaming/                          stream_run_summary.json & alerts.jsonl (git-ignored)
models/                               12 trained models + self-contained best_model.joblib
tests/                                20 pytest tests (test_features, test_streaming, test_optimization, test_api)
```

---

## Tech Stack
- **Distributed & Data**: Python `3.14` (local `.venv`) / `3.12-slim` (Docker), Dask, Dask-ML, Distributed, Pandas, NumPy, PyArrow (Parquet)
- **ML & Evaluation**: XGBoost (`xgboost.dask` + `inplace_predict`), scikit-learn, SciPy, Joblib
- **Streaming & Serving**: Apache Kafka (`3.9.0`, KRaft mode — no ZooKeeper), `kafka-python-ng`, FastAPI, Uvicorn, Pydantic v2, Prometheus (`prometheus_client`), HTTPX, Requests
- **Visualization & Tooling**: Matplotlib, Seaborn, Bokeh (Dask `:8787`), Jupyter, Pytest, Docker Compose, `uv`

---

## Setup (Local Environment)
Run all commands from the project root (the folder containing `requirements.txt` and `scripts/`).

### Option A — Existing `.venv` (recommended on Windows PowerShell)
```powershell
.venv\Scripts\python.exe --version
```
If `.venv` does not exist yet, create it and install dependencies with `uv` (or `pip`):
```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```
*(Or with standard `pip`: `python -m venv .venv` then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.)*

On **macOS / Linux / activated venv**, replace `.venv\Scripts\python.exe` with `python`.

---

## Running Tasks 1–4 (EDA, Features, Modeling, Evaluation)
Run end-to-end on a single Dask `LocalCluster`:
```powershell
.venv\Scripts\python.exe scripts/run_all.py
```
Or run step by step:
```powershell
.venv\Scripts\python.exe scripts/01_eda.py                  # Task 1: EDA & eda_01..06.png
.venv\Scripts\python.exe scripts/02_preprocess_features.py  # Task 1–2: group split, features, scaling, selection
.venv\Scripts\python.exe scripts/03_train_models.py         # Task 3: 3-fold group-CV tuning + 4 models x 3 feature sets
.venv\Scripts\python.exe scripts/04_evaluate.py             # Task 4: leak-free 5-fold CV, calibration, errors, eval_01..08.png
```
- While running, view the live **Dask dashboard** at http://localhost:8787.
- Task 4 caches CV folds in `reports/metrics/cv_cache/` (delete that folder to recompute CV from scratch).
- `data/processed/split_fingerprint.json` automatically clears stale CV caches and old models when the split or feature signature changes.

---

## Running Task 5 (Real-Time Detection Pipeline & Alerting)
**Classify sample raw URLs with console alerts:**
```powershell
.venv\Scripts\python.exe scripts/05_run_streaming.py --mode urls
```
**Classify URLs from your own text file (one URL per line) with live HTTP redirect probing:**
```powershell
.venv\Scripts\python.exe scripts/05_run_streaming.py --mode urls --urls-file my_urls.txt --fetch-redirects
```
**Replay 5,000 rows from the held-out test set (generates `stream_01_monitoring_and_alerts.png` and `stream_run_summary.json`):**
```powershell
.venv\Scripts\python.exe scripts/05_run_streaming.py --mode replay --max-events 5000 --batch-size 256 --no-console-alerts
```
**Optional CLI flags:**
- `--operating-point default_0.5|max_f1_oof|recall>=0.95_oof|<float>` — choose alert threshold
- `--rate <events_per_sec>` — throttle replay speed
- `--webhook-url <url>` — POST alert JSON payloads to Slack/Discord/custom webhook
- `--scheduler tcp://localhost:8786` — connect to a remote Dask scheduler instead of starting a `LocalCluster`
- `--mode kafka` / `--mode produce-kafka` — consume from or publish to Apache Kafka (see Docker section below)

---

## Running Task 6 (Performance Optimization Benchmarks)
Runs 5 benchmarks on replicated Parquet datasets (100K → 5M rows; temporary files in `data/processed/bench_tmp` are automatically deleted afterward):
```powershell
.venv\Scripts\python.exe scripts/06_benchmark_optimization.py
```
Outputs:
- `reports/metrics/optimization_scale.csv` — Pandas vs. Dask scaling (`1x`, `5x`, `15x`, `30x`, plus Dask out-of-core `50x`)
- `reports/metrics/optimization_partitions.csv` — partition sweep (`2, 4, 8, 16, 32, 64`)
- `reports/metrics/optimization_topology.csv` — worker × thread sweep (`1×4, 2×2, 4×1, 4×2, 8×1`)
- `reports/metrics/optimization_inference.csv` — inference path ablation + streaming `batch_size` sweep
- `reports/metrics/optimization_memory.csv` — in-memory (`int64→int16`, `float64→float32`) & disk (CSV vs. Parquet) savings
- `reports/metrics/optimization_summary.json` & `reports/figures/opt_01..04.png`

---

## Running Task 7 Locally (FastAPI + Live Monitoring Dashboard)
**Terminal 1 — Start the API server:**
```powershell
.venv\Scripts\python.exe scripts/07_serve_api.py
```
Open in your browser:
- **Live Monitoring Dashboard** (with `Sample Phishing`, `Sample Benign`, and `Run Mixed Batch (6 URLs)` test buttons): http://localhost:8000/dashboard
- **Interactive Swagger API Docs**: http://localhost:8000/docs
- **Prometheus Metrics**: http://localhost:8000/metrics

**Terminal 2 — Test endpoints from PowerShell:**
```powershell
# Health & model status
Invoke-RestMethod http://localhost:8000/health

# Score a single URL
$body = @{ url = "http://login-secure.paypal.verify-account-now.com/auth/update?id=991&token=abc@evil%20" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body

# Score a batch of URLs
$batch = @{
  items = @(
    @{ url = "https://github.com" },
    @{ url = "http://account-verify.microsoft-support-login.xyz/signin/reset?redirect=true&ref=mail" }
  )
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict_batch -ContentType "application/json" -Body $batch

# View recent triggered alerts & deduplication stats
Invoke-RestMethod http://localhost:8000/alerts
```

*(Note: when running locally, `scripts/07_serve_api.py` binds to `127.0.0.1:8000` by default. Inside Docker it binds to `0.0.0.0:8000` for port forwarding.)*

---

## Running the Full Docker Stack (Apache Kafka KRaft + Dask + API + Streamer)
Make sure **Docker Desktop** is running (`docker info` should succeed).

**1. Build & start all 6 containers (`dask-scheduler`, 2× `dask-worker`, `kafka`, `phishing-api`, `phishing-streamer`):**
```powershell
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml ps
```
*(After the first build, use `up -d` to start quickly without rebuilding.)*

**2. Port Reference:**
| Port | Protocol | Purpose |
| :--- | :--- | :--- |
| **`8000`** | HTTP | FastAPI & Monitoring Dashboard: http://localhost:8000/dashboard, `/docs`, `/metrics`, `/health` |
| **`8787`** | HTTP | Dask Cluster Dashboard: http://localhost:8787 *(check the **Workers** tab — 2 workers connected)* |
| **`8786`** | TCP RPC *(not a web page)* | Dask scheduler endpoint used by workers & Python `Client("tcp://localhost:8786")` |
| **`9092`** | Kafka binary *(not a web page)* | Apache Kafka broker endpoint for producers/consumers (`--bootstrap-servers localhost:9092`) |

> Opening `http://localhost:8786/` or `http://localhost:9092/` in a browser will fail because they are **binary TCP protocol ports**, not HTTP pages.

**3. Test live Apache Kafka → Dask Workers → Alerts flow (in a second terminal):**
```powershell
.venv\Scripts\python.exe scripts/05_run_streaming.py --mode produce-kafka --bootstrap-servers localhost:9092
docker compose -f docker/docker-compose.yml logs --tail 20 phishing-streamer
```
Alerts are printed to `phishing-streamer` logs, published to Kafka topic `phishing.alerts`, and appended to `reports/streaming/alerts.jsonl`.

**4. Useful Docker commands:**
```powershell
# Follow live logs
docker compose -f docker/docker-compose.yml logs -f phishing-streamer phishing-api

# Validate docker-compose.yml syntax
docker compose -f docker/docker-compose.yml config --quiet

# Stop & remove containers and network
docker compose -f docker/docker-compose.yml down

# Full clean rebuild (clear images & BuildKit cache)
docker compose -f docker/docker-compose.yml down --rmi local
docker builder prune -af
docker compose -f docker/docker-compose.yml build --no-cache
docker compose -f docker/docker-compose.yml up -d
```

---

## Running Tests & Notebook
**Run all 20 automated tests (Tasks 1–7):**
```powershell
.venv\Scripts\python.exe -m pytest -v tests
```
Test suites:
- `tests/test_features.py` (6 tests): engineered features, Dask↔pandas parity, one-hot sums, zero-overlap group split, collinearity-pruned selection, metrics & threshold helpers
- `tests/test_streaming.py` (4 tests): URL extraction, `inplace_predict` parity, alert severity/dedup/JSONL/live HTTP webhook, end-to-end Dask streaming in `replay` and `urls` modes
- `tests/test_optimization.py` (4 tests): pure-NumPy↔pandas feature parity, fast-path scoring parity, lossless `int16` downcasting, `dask_client` topology overrides
- `tests/test_api.py` (6 tests): `/health`, `/predict` (URL & feature dict parity), `/predict_batch`, `/alerts`, `/metrics`, `422` validation, `/dashboard` HTML & example buttons

**Quick syntax check:**
```powershell
.venv\Scripts\python.exe -m compileall -q src scripts tests
```

**Jupyter Notebook (Tasks 1–6):**
```powershell
.venv\Scripts\python.exe -m jupyter notebook notebooks/phishing_dask.ipynb
```
*(Regenerate from script with `.venv\Scripts\python.exe notebooks/build_notebook.py`. `RETRAIN = False` loads saved Task 1–4 artifacts quickly.)*

---

## Viewing Results & Key Metrics
- **Auto-generated Tasks 1–4 summary**: `reports/summary.md`
- **Metric files**: `reports/metrics/*.csv|json`, `reports/streaming/stream_run_summary.json`
- **Plots (`reports/figures/`)**: `eda_01..06.png`, `eval_01..08.png`, `stream_01_monitoring_and_alerts.png`, `opt_01..04.png`

### Tasks 1–4 — Modeling & Evaluation (Best: `xgboost_dask` / `engineered`)
Tuned via 3-fold `StratifiedGroupKFold` (`n_estimators=300`, `max_depth=8`, `learning_rate=0.05`, `min_child_weight=5`, `reg_lambda=5.0`):
- **5-fold leak-free Group CV** *(most reliable estimate)*: PR-AUC `0.9303 ± 0.0074`, F1 `0.8447 ± 0.0123`, ROC-AUC `0.9565 ± 0.0037` (train-to-CV F1 gap: `0.0211`).
- **Hold-out test (`thr=0.5`)**: accuracy `0.8981`, balanced accuracy `0.9012`, precision `0.8254`, recall `0.9125`, F1 `0.8668`, ROC-AUC `0.9661`, PR-AUC `0.9468`, Brier `0.0724`, log-loss `0.2361`.
- **Operating points (chosen from train OOF)**: `default_0.5` (`0.50`), `max_f1_oof` (`0.52`, F1 `0.8679`, acc `0.8999`), `recall>=0.95_oof` (`0.31`, recall `0.9542`, acc `0.8741`).
- **Balanced vs. unweighted ablation**: unweighted improves calibration (`Brier 0.0680` vs `0.0724`, `log-loss 0.2242` vs `0.2361`, acc `0.9029`); balanced favors recall (`0.9125` vs `0.8726`).

### Task 5 — Real-Time Pipeline (`5,000` test-set events, `batch_size=256`)
- Throughput: **`2,896 events/s`** (batch latency `p50=539 ms`, `p95=629 ms`, `p99=653 ms`)
- Alerting (`thr=0.52`, 60s cooldown): **`1,227` emitted** (`324 HIGH`, `903 CRITICAL`), **`1,060` duplicate alerts suppressed**, `0` sink errors
- Live Kafka test (`phishing.urls` → Dask workers → `phishing.alerts`): all 4 synthetic phishing URLs detected as `CRITICAL` (`p = 0.895–0.998`)

### Task 6 — Performance Optimization (16-CPU host)
- **Scaling (Pandas vs. Dask)**: **`4.72×`** speedup at `30×` (3.0M rows: `46.59s` → `9.88s`); `50×` (5.0M rows) runs out-of-core on Dask in `21.22s` (`235,841 rows/s`)
- **Partitioning (1.5M rows)**: `2` → `64` partitions cuts runtime from `12.37s` to **`2.87s`** (`522K rows/s`, **4.3×** faster)
- **Topology (1.5M rows)**: **`8×1`** (`2.57s`, `584K rows/s`) outperforms `4×1` (`5.68s`) and `1×4` (`5.10s`)
- **Inference & batching**: pure-NumPy `float32` + `inplace_predict` is **`3.06×`** faster than pandas `inplace_predict`; batch size `8192` reaches **`9,085 events/s`**
- **Memory & storage**: `int64 → int16` cuts raw RAM by **`75.6%`**; NumPy `float32` cuts engineered RAM by **`29.1%`**; compact Snappy Parquet cuts disk size by **`89.4%`** vs. CSV

---

## Maintenance & Updating Guidelines
- **Retraining on new labeled URLs**: append new rows (`RAW_COLS + phishing`) to `data/raw/web-page-phishing.csv` (or point `paths.raw_csv` in `config/config.yaml`), then run `.venv\Scripts\python.exe scripts/run_all.py`. `split_fingerprint.json` auto-invalidates old caches and models if the split or features change; rebuild Docker (`up -d --build`) to bake in the new `models/best_model.joblib`.
- **Alert threshold tuning**: adjust `streaming.operating_point` or `streaming.alerts.severity_thresholds` / `cooldown_seconds` in `config/config.yaml` — no retraining required.
- **Monitoring drift**: track `/metrics` (`phishing_predictions_total` phishing/severity ratio, `phishing_inference_latency_seconds`) and periodically audit sampled alerts in `reports/streaming/alerts.jsonl` against newly confirmed labels.
- **Optional webhook / SMTP alerts**: set `streaming.alerts.webhook_url` in `config/config.yaml` or configure `ALERT_SMTP_HOST`, `ALERT_SMTP_PORT`, `ALERT_SMTP_USER`, `ALERT_SMTP_PASSWORD`, `ALERT_SMTP_TO`, `ALERT_SMTP_FROM`.

---

## Limitations
- The dataset has **no raw URL text, page HTML/JS, HTTPS/TLS certificate, domain age, or form behavior**, so keyword/content/WHOIS features cannot be built here. As a result, long benign paths (e.g., `en.wikipedia.org/wiki/Phishing` or `stackoverflow.com/questions`) can occasionally trigger false positives in live URL mode.
- **~80% of rows are duplicates** (`90.6%` Legitimate vs. `56.4%` Phishing), and **`9.6%` of feature vectors carry both labels** (`61.5%` of rows). Theoretical Bayes accuracy ceiling is **`92.3%`** overall (**`93.5%`** on this test split).
- Error decomposition shows **`93.9%`** accuracy on pure-label test rows vs. **`87.0%`** on conflicting-label rows (ceiling **`88.9%`**).
- On the de-duplicated `(vector, label)` test set, the phishing share flips from **`36.3%` to `72.5%`**, lowering specificity (`0.5257` vs. `0.8899`); on majority-label unique vectors (4,071), accuracy is `0.8779` (balanced accuracy `0.7920`).
- Because the raw CSV is only ~4 MB, Dask's real speedup over pandas appears at scale (Task 6 benchmarks on 100K–5M rows).
