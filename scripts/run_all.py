"""Run Tasks 1-4 end to end on a single Dask cluster."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing.config import load_config
from phishing.data import dask_client
from phishing import eda, evaluation
from phishing.modeling import train_all
from phishing.pipeline import preprocess

if __name__ == "__main__":
    cfg = load_config()
    with dask_client(cfg):
        print("== Task 1: EDA");  eda.run(cfg)
        print("== Task 1-2: preprocessing + feature engineering");  preprocess(cfg)
        print("== Task 3: model training");         train_all(cfg)
        print("== Task 4: evaluation");           evaluation.run(cfg)
    print("Done. See reports/summary.md and reports/figures/")
