"""Task 1b + Task 2 - Preprocessing, feature engineering, scaling, train/test split.

Flow:   CSV -> Dask DataFrame -> group_id -> engineer_features -> group split
        -> StandardScaler (fit on TRAIN) -> Parquet (train/test, raw & scaled)
        -> feature selection (mutual information on train) -> feature_sets.json
"""
import json

import joblib
import numpy as np
import pandas as pd
from dask_ml.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif

from .data import add_group_id, load_raw, split_train_test
from .features import ENGINEERED_COLS, FEATURE_SETS, NUMERIC_TO_SCALE, TARGET


def _apply_scale(df: pd.DataFrame, mean: pd.Series, scale: pd.Series) -> pd.DataFrame:
    df = df.copy()
    cols = list(mean.index)
    df[cols] = (df[cols].astype("float64") - mean) / scale
    return df


def preprocess(cfg) -> dict:
    pdir, mdir = cfg["paths"]["processed_dir"], cfg["paths"]["metrics_dir"]
    seed = cfg["data"]["seed"]

    ddf = engineer_all(cfg)
    train, test = split_train_test(ddf, cfg["data"]["test_fraction"], seed)
    train, test = train.persist(), test.persist()
    _invalidate_if_split_changed(cfg, len(train), len(test), int(test["group_id"].sum().compute() % (2**61)))

    # Scaling: learn mean/std on TRAIN, then apply to test as well (avoids leakage)
    scaler = StandardScaler().fit(train[NUMERIC_TO_SCALE])
    mean = pd.Series(np.asarray(scaler.mean_, dtype=float), index=NUMERIC_TO_SCALE)
    scale = pd.Series(np.asarray(scaler.scale_, dtype=float), index=NUMERIC_TO_SCALE)
    scale = scale.replace(0, 1.0)
    meta_s = _apply_scale(train._meta, mean, scale)      # meta has float dtypes after scaling
    train_s = train.map_partitions(_apply_scale, mean, scale, meta=meta_s)
    test_s = test.map_partitions(_apply_scale, mean, scale, meta=meta_s)

    for name, frame in [("train", train), ("test", test), ("train_scaled", train_s), ("test_scaled", test_s)]:
        frame.to_parquet(pdir / f"{name}.parquet", write_index=False, overwrite=True)
    joblib.dump({"mean": mean, "scale": scale}, pdir / "scaler.joblib")

    # Feature selection: mutual information on a TRAIN sample (test is never used)
    tr = pd.read_parquet(pdir / "train_scaled.parquet")
    smp = tr.sample(n=min(20000, len(tr)), random_state=seed)
    mi = pd.Series(
        mutual_info_classif(smp[ENGINEERED_COLS], smp[TARGET], random_state=seed),
        index=ENGINEERED_COLS, name="mutual_info").sort_values(ascending=False)
    mi.round(5).to_csv(mdir / "feature_mutual_info.csv")
    sets = {k: list(v) for k, v in FEATURE_SETS.items()}
    sets["selected"] = mi.head(cfg["features"]["top_k"]).index.tolist()
    (pdir / "feature_sets.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")

    te = pd.read_parquet(pdir / "test.parquet", columns=["group_id", TARGET])
    if len(te) < 0.5 * cfg["data"]["test_fraction"] * (len(tr) + len(te)):
        raise RuntimeError(f"Test split is too small ({len(te)} rows) - check the group split.")
    report = {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "phishing_ratio_train": round(float(tr[TARGET].mean()), 4),
        "phishing_ratio_test": round(float(te[TARGET].mean()), 4),
        "groups_overlap_train_test": int(len(set(tr.group_id) & set(te.group_id))),
        "n_features": {k: len(v) for k, v in sets.items()},
        "scaled_columns": len(NUMERIC_TO_SCALE),
        "top_mutual_info": mi.head(10).round(4).to_dict(),
    }
    (mdir / "preprocess_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def engineer_all(cfg):
    """Dask DataFrame with the new features, group_id and the label."""
    from .features import engineer_features
    ddf = engineer_features(add_group_id(load_raw(cfg)))
    return ddf[ENGINEERED_COLS + ["group_id", TARGET]]


def _invalidate_if_split_changed(cfg, n_train, n_test, group_sum):
    """Cached CV results and trained models are only valid for the split they were built on."""
    import shutil
    fp_file = cfg["paths"]["processed_dir"] / "split_fingerprint.json"
    fp = {"n_train": int(n_train), "n_test": int(n_test), "test_group_sum": int(group_sum)}
    old = json.loads(fp_file.read_text()) if fp_file.exists() else None
    if old != fp:
        shutil.rmtree(cfg["paths"]["metrics_dir"] / "cv_cache", ignore_errors=True)
        for f in cfg["paths"]["models_dir"].glob("*.joblib"):
            f.unlink()
        print("[preprocess] split changed -> cleared cached CV results and old models")
    fp_file.write_text(json.dumps(fp), encoding="utf-8")
