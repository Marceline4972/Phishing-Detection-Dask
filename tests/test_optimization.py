from pathlib import Path
import sys

import dask
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishing.config import load_config
from phishing.features import (
    ENGINEERED_COLS,
    RAW_COLS,
    TARGET,
    downcast_raw_df,
    engineer_features_fast,
    engineer_features_pandas,
)
from phishing.inference import load_bundle, score_batch


def test_engineer_features_fast_matches_pandas():
    df = pd.read_csv(ROOT / "data" / "raw" / "web-page-phishing.csv").head(300)
    df.columns = [c.strip() for c in df.columns]
    expected = engineer_features_pandas(df[RAW_COLS])[ENGINEERED_COLS].to_numpy(dtype=np.float64)

    actual_f64 = engineer_features_fast(df, out_dtype=np.float64)
    actual_f32 = engineer_features_fast(df, out_dtype=np.float32)

    assert actual_f64.shape == expected.shape
    assert np.allclose(actual_f64, expected, atol=1e-12, rtol=1e-12)
    assert np.allclose(actual_f32, expected, atol=1e-5, rtol=1e-5)


def test_score_batch_fast_matches_standard():
    bundle = load_bundle(ROOT / "models" / "best_model.joblib")
    df = pd.read_csv(ROOT / "data" / "raw" / "web-page-phishing.csv").head(250)
    df.columns = [c.strip() for c in df.columns]
    p_fast = score_batch(df[RAW_COLS], bundle, use_inplace=True, use_fast_features=True)
    p_std = score_batch(df[RAW_COLS], bundle, use_inplace=False, use_fast_features=False)
    assert np.allclose(p_fast, p_std, atol=1e-5, rtol=1e-5)


def test_downcast_raw_df_saves_memory_losslessly():
    df = pd.read_csv(ROOT / "data" / "raw" / "web-page-phishing.csv")
    df.columns = [c.strip() for c in df.columns]
    cols = RAW_COLS + [TARGET]
    before_bytes = df[cols].memory_usage(deep=True).sum()
    compact = downcast_raw_df(df[cols])
    after_bytes = compact.memory_usage(deep=True).sum()

    assert after_bytes < 0.4 * before_bytes
    assert np.array_equal(df[cols].to_numpy(), compact[cols].to_numpy())


def test_dask_client_accepts_topology_overrides(dask_test_client):
    cfg = load_config()
    info = dask_test_client.scheduler_info()
    assert len(info["workers"]) == 2
    assert dask.config.get("distributed.worker.memory.target") == float(cfg["cluster"]["memory_target"])
    assert dask.config.get("distributed.worker.memory.spill") == float(cfg["cluster"]["memory_spill"])
    assert dask.config.get("distributed.worker.memory.pause") == float(cfg["cluster"]["memory_pause"])
