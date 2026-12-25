"""Task 1b + Task 2 - Preprocessing, feature engineering, scaling, train/test split.

Flow:   CSV -> Dask DataFrame -> group_id -> engineer_features -> group split
        -> StandardScaler (fit on TRAIN) -> Parquet (train/test, raw & scaled)
        -> redundancy-aware feature selection (MI + Spearman pruning on train) -> feature_sets.json
"""
import hashlib
import json
import shutil

import joblib
import numpy as np
import pandas as pd
from dask_ml.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif

from .data import add_group_id, load_raw, split_train_test
from .features import ALL_FEATURE_COLS, ENGINEERED_COLS, FEATURE_SETS, NUMERIC_TO_SCALE, TARGET

PIPELINE_VERSION = "v2_refined"


def _apply_scale(df: pd.DataFrame, mean: pd.Series, scale: pd.Series) -> pd.DataFrame:
    df = df.copy()
    cols = list(mean.index)
    df[cols] = (df[cols].astype("float64") - mean) / scale
    return df


def select_features_mrmr(
    df: pd.DataFrame,
    candidate_cols: list,
    target_col: str = TARGET,
    top_k: int = 15,
    corr_threshold: float = 0.85,
    max_rows: int = 20000,
    seed: int = 42,
):
    """Select top_k features by mutual information while pruning redundant collinear pairs."""
    smp = df.sample(n=min(max_rows, len(df)), random_state=seed) if len(df) > max_rows else df
    X = smp[candidate_cols]
    y = smp[target_col].astype(int)
    mi = pd.Series(
        mutual_info_classif(X, y, random_state=seed),
        index=candidate_cols,
        name="mutual_info",
    ).sort_values(ascending=False)

    corr = X[mi.index].corr(method="spearman").abs().fillna(0.0)
    selected = []
    dropped_with = {}
    for col in mi.index:
        if len(selected) >= top_k:
            break
        hit = next((s for s in selected if corr.loc[col, s] >= corr_threshold), None)
        if hit is None:
            selected.append(col)
        else:
            dropped_with[col] = hit

    # Backfill by descending MI if pruning was too aggressive to reach top_k.
    if len(selected) < min(top_k, len(mi)):
        for col in mi.index:
            if len(selected) >= top_k:
                break
            if col not in selected:
                selected.append(col)
                dropped_with[col] = f"backfilled ({dropped_with.get(col, '')})"

    report_df = pd.DataFrame({
        "mutual_info": mi,
        "selected": [c in selected for c in mi.index],
        "dropped_redundant_with": [dropped_with.get(c, "") for c in mi.index],
    })
    report_df.index.name = "feature"
    return selected, report_df


def _feature_signature(cfg, selected_cols: list) -> str:
    payload = {
        "version": PIPELINE_VERSION,
        "all_cols": ALL_FEATURE_COLS,
        "engineered_cols": ENGINEERED_COLS,
        "selected_cols": selected_cols,
        "corr_threshold": cfg["features"].get("corr_threshold", 0.85),
        "top_k": cfg["features"]["top_k"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def preprocess(cfg) -> dict:
    pdir, mdir = cfg["paths"]["processed_dir"], cfg["paths"]["metrics_dir"]
    seed = cfg["data"]["seed"]
    top_k = cfg["features"]["top_k"]
    corr_threshold = float(cfg["features"].get("corr_threshold", 0.85))

    ddf = engineer_all(cfg)
    train, test = split_train_test(ddf, cfg["data"]["test_fraction"], seed)
    train, test = train.persist(), test.persist()
    n_train, n_test = int(len(train)), int(len(test))
    test_group_sum = int(test["group_id"].sum().compute() % (2**61))

    # Scaling: learn mean/std on TRAIN, then apply to test as well (avoids leakage).
    # Tree models now consume unscaled Parquet; scaler.joblib is kept for diagnostics/reference.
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

    # Feature selection: redundancy-aware MI on a TRAIN sample (test is never used)
    tr = pd.read_parquet(pdir / "train.parquet")
    selected_cols, mi_report = select_features_mrmr(
        tr, ENGINEERED_COLS, TARGET, top_k=top_k, corr_threshold=corr_threshold, seed=seed
    )
    mi_report.round({"mutual_info": 5}).to_csv(mdir / "feature_mutual_info.csv")
    sets = {k: list(v) for k, v in FEATURE_SETS.items()}
    sets["selected"] = selected_cols
    (pdir / "feature_sets.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")

    # Invalidate cached CV results and old models if split OR feature signature changed
    sig = _feature_signature(cfg, selected_cols)
    _invalidate_if_split_changed(cfg, n_train, n_test, test_group_sum, sig)

    te = pd.read_parquet(pdir / "test.parquet", columns=["group_id", TARGET])
    if len(te) < 0.5 * cfg["data"]["test_fraction"] * (len(tr) + len(te)):
        raise RuntimeError(f"Test split is too small ({len(te)} rows) - check the group split.")
    report = {
        "pipeline_version": PIPELINE_VERSION,
        "feature_signature": sig,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "phishing_ratio_train": round(float(tr[TARGET].mean()), 4),
        "phishing_ratio_test": round(float(te[TARGET].mean()), 4),
        "groups_overlap_train_test": int(len(set(tr.group_id) & set(te.group_id))),
        "n_features": {k: len(v) for k, v in sets.items()},
        "scaled_columns": len(NUMERIC_TO_SCALE),
        "selection_method": "mi_redundancy_pruned",
        "corr_threshold": corr_threshold,
        "selected_features": selected_cols,
        "n_dropped_redundant": int((mi_report["dropped_redundant_with"] != "").sum()),
        "top_mutual_info": mi_report["mutual_info"].head(10).round(4).to_dict(),
    }
    (mdir / "preprocess_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def engineer_all(cfg):
    """Dask DataFrame with raw + engineered features, group_id and the label."""
    from .features import engineer_features
    ddf = engineer_features(add_group_id(load_raw(cfg)))
    return ddf[ALL_FEATURE_COLS + ["group_id", TARGET]]


def _invalidate_if_split_changed(cfg, n_train, n_test, group_sum, feature_signature=None):
    """Cached CV results and trained models are only valid for the split & features they were built on."""
    fp_file = cfg["paths"]["processed_dir"] / "split_fingerprint.json"
    fp = {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "test_group_sum": int(group_sum),
        "pipeline_version": PIPELINE_VERSION,
        "feature_signature": feature_signature,
    }
    old = json.loads(fp_file.read_text()) if fp_file.exists() else None
    if old != fp:
        shutil.rmtree(cfg["paths"]["metrics_dir"] / "cv_cache", ignore_errors=True)
        for f in cfg["paths"]["models_dir"].glob("*.joblib"):
            f.unlink()
        print("[preprocess] split/feature signature changed -> cleared cached CV results and old models")
    fp_file.write_text(json.dumps(fp, indent=2), encoding="utf-8")
