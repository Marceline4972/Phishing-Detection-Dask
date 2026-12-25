"""Shared model loading, feature preparation, and fast batch scoring for serving/streaming."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import ENGINEERED_COL_INDEX, ENGINEERED_COLS, RAW_COLS, engineer_features_fast, engineer_features_pandas

REQUIRED_BUNDLE_KEYS = ("model", "columns", "raw_columns", "needs_engineering", "thresholds")


def load_bundle(path: str | Path) -> dict:
    """Load a self-contained model artifact saved by evaluation.py."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    bundle = joblib.load(path)
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"Model bundle {path} missing required keys: {missing}")
    return bundle


def prepare_features(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Transform raw feature rows into the exact feature matrix expected by the bundle."""
    if df.empty:
        return pd.DataFrame(columns=bundle["columns"])

    raw_cols = bundle["raw_columns"]
    # If all engineered columns are already present, select them directly to avoid rework.
    if all(c in df.columns for c in bundle["columns"]):
        return df[bundle["columns"]]

    work = df.copy()
    for col in raw_cols:
        if col not in work.columns:
            work[col] = -1 if col == "n_redirection" else 0
    work = work[raw_cols]
    if bundle["needs_engineering"]:
        work = engineer_features_pandas(work)
    return work[bundle["columns"]]


def _score_fast_numpy(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Zero-DataFrame feature extraction + float32 contiguous inplace_predict fast path."""
    raw_cols = bundle["raw_columns"]
    cols = bundle["columns"]
    if all(c in df.columns for c in cols):
        arr = df[cols].to_numpy(dtype=np.float32, copy=False)
    elif raw_cols == RAW_COLS and bundle["needs_engineering"] and all(c in df.columns for c in RAW_COLS):
        eng = engineer_features_fast(df, out_dtype=np.float32)
        if cols == ENGINEERED_COLS:
            arr = eng
        else:
            sel_idx = [ENGINEERED_COL_INDEX[c] for c in cols]
            arr = eng[:, sel_idx]
    else:
        X = prepare_features(df, bundle)
        arr = X.to_numpy(dtype=np.float32, copy=False)
    preds = bundle["model"].booster_.inplace_predict(arr)
    return np.asarray(preds, dtype=np.float64)


def score_batch(
    df: pd.DataFrame,
    bundle: dict,
    use_inplace: bool = True,
    use_fast_features: bool = True,
) -> np.ndarray:
    """Worker-safe scoring function for a broadcasted model bundle.

    Uses pure-NumPy float32 feature extraction + zero-copy XGBoost `inplace_predict`
    when available for lower latency and higher throughput.
    """
    if df.empty:
        return np.empty(0, dtype=np.float64)

    model = bundle["model"]
    if use_inplace and hasattr(model, "booster_"):
        if use_fast_features:
            return _score_fast_numpy(df, bundle)
        X = prepare_features(df, bundle)
        arr = X.to_numpy(dtype=np.float32, copy=False)
        preds = model.booster_.inplace_predict(arr)
        return np.asarray(preds, dtype=np.float64)
    X = prepare_features(df, bundle)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)


def resolve_threshold(bundle: dict, operating_point: str | float | None = None) -> float:
    """Resolve a decision threshold name (e.g. 'max_f1_oof') or float value."""
    thresholds = bundle.get("thresholds", {})
    if operating_point is None:
        return float(thresholds.get("max_f1_oof", thresholds.get("default_0.5", 0.5)))
    if isinstance(operating_point, (int, float)):
        return float(operating_point)
    if operating_point in thresholds:
        return float(thresholds[operating_point])
    try:
        return float(operating_point)
    except ValueError as exc:
        raise ValueError(
            f"Unknown operating_point {operating_point!r}. Available: {sorted(thresholds)}"
        ) from exc


def classify_severity(prob: float, severity_thresholds: dict | None = None) -> str:
    """Map a phishing probability to an alert severity tier."""
    st = severity_thresholds or {"medium": 0.31, "high": 0.52, "critical": 0.85}
    if prob >= float(st.get("critical", 0.85)):
        return "CRITICAL"
    if prob >= float(st.get("high", 0.52)):
        return "HIGH"
    if prob >= float(st.get("medium", 0.31)):
        return "MEDIUM"
    return "BENIGN"
