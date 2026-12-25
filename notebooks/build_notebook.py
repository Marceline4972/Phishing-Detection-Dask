"""Generate notebooks/phishing_dask.ipynb (run: python notebooks/build_notebook.py)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

md("""# Phishing Web Page Detection with Dask - Tasks 1 to 6
This notebook walks through: **(1)** EDA & preprocessing, **(2)** feature engineering, **(3)** modelling, **(4)** evaluation, **(5)** real-time detection pipeline & alerting, and **(6)** performance optimization & scaling benchmarks.
The source code lives in `src/phishing/`; the notebook calls the same functions so results match the scripts.""")

code("""import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from IPython.display import Image, display
from phishing.config import load_config
from phishing.data import dask_client
from phishing import eda, evaluation
from phishing.modeling import train_all
from phishing.pipeline import preprocess

RETRAIN = False   # True: retrain everything (a few minutes); False: read saved results
cfg = load_config()
FIG, MET = cfg["paths"]["figures_dir"], cfg["paths"]["metrics_dir"]
show = lambda name: display(Image(filename=str(FIG / name)))
cm = dask_client(cfg); client = cm.__enter__(); client""")

md("## Task 1 - Data investigation & preprocessing (Dask DataFrame)")
code("""summary = eda.run(cfg)
print(json.dumps({k: summary[k] for k in ["shape","npartitions","missing_total","negative_values","label_counts","phishing_ratio","bayes_ceiling_accuracy"]}, indent=2, ensure_ascii=False))
print(json.dumps(summary["duplicates"], indent=2))""")
code("""show("eda_01_label_and_duplicates.png"); show("eda_02_url_length.png")""")
code("""show("eda_03_correlation.png"); show("eda_06_top_features.png")
pd.read_csv(MET / "eda_mean_by_class.csv", index_col=0).round(3)""")
md("""**EDA observations**
- The data is clean (no missing values), but `n_redirection` has a sentinel value `-1` in ~7% of rows -> handled separately in Task 2.
- ~80% of rows are duplicates; ~9.6% of feature vectors appear with both labels (covering ~61% of rows) -> there is a performance *ceiling* (theoretical accuracy about 92%). That is why train/test must be split **by group** to avoid leakage.
- `n_slash`, `url_length` and `n_equal` correlate most strongly with the phishing label.""")

md("## Task 2 - Feature engineering, scaling & encoding")
code("""report = preprocess(cfg)
print(json.dumps(report, indent=2))
sets = json.loads((cfg["paths"]["processed_dir"] / "feature_sets.json").read_text())
{k: len(v) for k, v in sets.items()}""")
code("""pd.read_csv(MET / "feature_mutual_info.csv", index_col=0).head(15)""")

md("## Task 3 - Model development (4 models x 3 feature sets)")
code("""if RETRAIN:
    hold = train_all(cfg)
else:
    hold = pd.read_csv(MET / "holdout_results.csv")
hold[["feature_set","model","fit_seconds","test_precision","test_recall","test_f1","test_roc_auc","test_pr_auc","test_brier_score","test_log_loss"]].round(4)""")
code("""tuning_path = MET / "tuning_results.csv"
if tuning_path.exists():
    pd.read_csv(tuning_path).sort_values(["model", "val_pr_auc_mean"], ascending=[True, False]).groupby("model").head(2)""")
code("""show("eval_01_model_comparison.png")""")

md("## Task 4 - Evaluation: metrics, cross-validation, thresholds, feature importance")
code("""final = evaluation.run(cfg)   # uses the CV cache if present (delete reports/metrics/cv_cache to recompute)
print(json.dumps(final["selection"], indent=2))
pd.read_csv(MET / "cv_summary.csv").round(4)""")
code("""show("eval_05_cv_boxplot.png"); show("eval_06_overfitting.png")""")
code("""show("eval_02_roc_pr.png"); show("eval_03_confusion_matrix.png")
pd.read_csv(MET / "final_test_operating_points.csv").round(4)""")
code("""show("eval_04_threshold_tradeoff.png"); show("eval_07_feature_importance.png")""")
code("""cal_path = MET / "calibration_ablation.csv"
if cal_path.exists():
    display(pd.read_csv(cal_path).round(4))
show("eval_08_calibration_and_errors.png")""")

md("## Task 5 - Real-Time Detection Pipeline & Alerting")
code("""from phishing.streaming import AlertManager, RealtimePhishingPipeline, URLCrawlerSource

stream_summary_path = ROOT / "reports" / "streaming" / "stream_run_summary.json"
if stream_summary_path.exists():
    print(json.dumps(json.loads(stream_summary_path.read_text(encoding="utf-8")), indent=2))
if (FIG / "stream_01_monitoring_and_alerts.png").exists():
    show("stream_01_monitoring_and_alerts.png")""")
code("""sample_urls = [
    "https://www.google.com",
    "https://github.com",
    "http://login-secure.paypal.verify-account-now.com/auth/update?id=991&token=abc@evil%20",
    "http://192.168.1.10/bank-security-check/confirm_password.php?user=admin&session=12345",
]
demo_am = AlertManager(sinks=[], alert_threshold=0.52, cooldown_seconds=0.0)
demo_pipe = RealtimePhishingPipeline(cfg, client=client, alert_manager=demo_am)
demo_res = demo_pipe.run(URLCrawlerSource(sample_urls), batch_size=16, write_summary=False)
print("Live URL demo:", demo_res["events_processed"], "events,", demo_res["flagged_events"], "flagged")
pd.DataFrame(list(demo_am.recent_alerts))[["severity", "probability", "url", "source"]]""")

md("## Task 6 - Performance Optimization & Scaling Benchmarks")
code("""opt_summary_path = MET / "optimization_summary.json"
if opt_summary_path.exists():
    print(json.dumps(json.loads(opt_summary_path.read_text(encoding="utf-8")), indent=2))
for name in ("optimization_scale.csv", "optimization_partitions.csv", "optimization_topology.csv", "optimization_inference.csv", "optimization_memory.csv"):
    p = MET / name
    if p.exists():
        print(f"\\n--- {name} ---")
        display(pd.read_csv(p))""")
code("""for fig_name in (
    "opt_01_scale_pandas_vs_dask.png",
    "opt_02_partition_and_topology.png",
    "opt_03_inference_throughput_latency.png",
    "opt_04_memory_optimization.png",
):
    if (FIG / fig_name).exists():
        show(fig_name)""")
code("""cm.__exit__(None, None, None)""")

nbf.write(nb, Path(__file__).with_name("phishing_dask.ipynb"))
