import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dask.dataframe as dd
import numpy as np
import pandas as pd

from phishing.data import add_group_id, split_train_test
from phishing.evaluation import pick_thresholds
from phishing.features import (
    ENGINEERED_COLS,
    RAW_COLS,
    TARGET,
    engineer_features,
    engineer_features_pandas,
)
from phishing.metrics import compute_metrics
from phishing.pipeline import select_features_mrmr


def _toy_pd(n=400):
    rows = []
    for i in range(n):
        r = {c: (i * (j + 3)) % 5 for j, c in enumerate(RAW_COLS)}
        r["url_length"] = 10 + (i % 7) * 15
        r["n_redirection"] = -1 if i % 11 == 0 else i % 3
        r[TARGET] = int(i % 3 == 0)
        rows.append(r)
    return pd.DataFrame(rows)


def _toy(n=400):
    return dd.from_pandas(_toy_pd(n), npartitions=3)


def test_engineered_columns_present_and_finite():
    out = engineer_features(add_group_id(_toy())).compute()
    assert set(ENGINEERED_COLS) <= set(out.columns)
    assert "n_redirection" not in ENGINEERED_COLS
    assert out[ENGINEERED_COLS].notna().all().all()
    assert (out["n_redirection_clean"] >= 0).all()
    assert out["redirection_unknown"].sum() > 0
    assert (out["special_char_entropy"] >= 0).all()
    assert (out["distinct_special_types"] >= 0).all()


def test_dask_and_pandas_feature_parity():
    df = _toy_pd(200)
    out_pd = engineer_features_pandas(df)
    out_dd = engineer_features(dd.from_pandas(df, npartitions=3)).compute().sort_index()
    assert set(ENGINEERED_COLS) <= set(out_pd.columns)
    pd.testing.assert_frame_equal(
        out_pd[ENGINEERED_COLS].reset_index(drop=True),
        out_dd[ENGINEERED_COLS].reset_index(drop=True),
        check_dtype=False,
        atol=1e-12,
        rtol=1e-12,
    )


def test_one_hot_groups_sum_to_one():
    out = engineer_features(add_group_id(_toy())).compute()
    for prefix in ("length_bucket_", "special_level_"):
        cols = [c for c in out.columns if c.startswith(prefix)]
        assert (out[cols].sum(axis=1) == 1).all()


def test_group_split_has_no_overlap():
    ddf = add_group_id(_toy())
    tr, te = split_train_test(ddf, 0.2, 0)
    assert set(tr.group_id.compute()).isdisjoint(set(te.group_id.compute()))
    assert len(tr) + len(te) == len(ddf)


def test_redundancy_aware_selection_prunes_collinear():
    rng = np.random.default_rng(42)
    n = 600
    x1 = rng.normal(size=n)
    x2 = x1 * 2.0 + 1.0  # perfectly collinear with x1
    x3 = rng.normal(size=n)
    x4 = rng.normal(size=n)
    y = ((x1 + 0.8 * x3) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, TARGET: y})
    sel, report = select_features_mrmr(
        df, ["x1", "x2", "x3", "x4"], TARGET, top_k=2, corr_threshold=0.85, seed=42
    )
    assert len(sel) == 2
    assert not ({"x1", "x2"} <= set(sel))
    assert (report["dropped_redundant_with"] != "").sum() >= 1


def test_metrics_and_threshold_helpers():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.2, 0.35, 0.6, 0.45, 0.7, 0.85, 0.95])
    m = compute_metrics(y, p, thr=0.5)
    assert 0.0 <= m["brier_score"] <= 1.0
    assert m["log_loss"] > 0.0
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["pr_auc"] <= 1.0
    thr_f1, thr_rec, fine = pick_thresholds(y, p, recall_target=0.95)
    assert 0.01 <= thr_f1 <= 0.99
    assert compute_metrics(y, p, thr=thr_rec)["recall"] >= 0.95
    assert len(fine) > 50
