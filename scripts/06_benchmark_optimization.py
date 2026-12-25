"""Task 6: Run Dask performance optimization and scaling benchmarks."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishing.config import load_config
from phishing.optimization import run

if __name__ == "__main__":
    cfg = load_config()
    summary = run(cfg)
    print("\n=== Task 6 Optimization Summary ===")
    print(json.dumps(summary, indent=2))
    print("Artifacts written to reports/metrics/optimization_*.csv|json and reports/figures/opt_01..04.png")
