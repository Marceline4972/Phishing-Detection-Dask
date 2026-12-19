"""Task 1b + 2: preprocessing, feature engineering, scaling, train/test split."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing.config import load_config
from phishing.data import dask_client
from phishing.pipeline import preprocess

if __name__ == "__main__":
    cfg = load_config()
    with dask_client(cfg):
        print(json.dumps(preprocess(cfg), indent=2))
