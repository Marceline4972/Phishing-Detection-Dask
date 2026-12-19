"""Task 1a: exploratory data analysis (EDA) with Dask."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing.config import load_config
from phishing.data import dask_client
from phishing import eda

if __name__ == "__main__":
    cfg = load_config()
    with dask_client(cfg):
        print(json.dumps(eda.run(cfg), indent=2, ensure_ascii=False))
