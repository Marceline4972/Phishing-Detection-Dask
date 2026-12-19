"""Load the configuration and create output directories."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    for key in ("processed_dir", "figures_dir", "metrics_dir", "models_dir"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    return cfg
