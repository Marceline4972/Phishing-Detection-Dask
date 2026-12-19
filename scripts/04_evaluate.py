"""Task 4: cross-validation, final evaluation, thresholds, feature importance.

Usage: python scripts/04_evaluate.py [time_budget_seconds]
With a time budget, CV stops when it runs out and resumes from cache on the next run.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing.config import load_config
from phishing.data import dask_client
from phishing import evaluation

if __name__ == "__main__":
    cfg = load_config()
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else None   # seconds; re-run to resume from cache
    with dask_client(cfg):
        if budget:
            if not evaluation.run_cv(cfg, time_budget=budget):
                print("CV not finished yet - run this command again to resume (results are cached)."); sys.exit(0)
        print(json.dumps(evaluation.run(cfg), indent=2, ensure_ascii=False))
