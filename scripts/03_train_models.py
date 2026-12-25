"""Task 3: train and compare models / feature sets."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing.config import load_config
from phishing.data import dask_client
from phishing.modeling import train_all

if __name__ == "__main__":
    cfg = load_config()
    with dask_client(cfg):
        res = train_all(cfg)
    cols = ["feature_set", "model", "fit_seconds", "train_f1", "test_accuracy", "test_precision",
            "test_recall", "test_f1", "test_roc_auc", "test_pr_auc", "test_brier_score"]
    print(res[cols].round(4).to_string(index=False))
