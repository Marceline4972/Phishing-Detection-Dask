import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dask.dataframe as dd
import pandas as pd

from phishing.data import add_group_id, split_train_test
from phishing.features import ENGINEERED_COLS, RAW_COLS, TARGET, engineer_features


def _toy(n=400):
    rows = []
    for i in range(n):
        r = {c: (i * (j + 3)) % 5 for j, c in enumerate(RAW_COLS)}
        r["url_length"] = 10 + (i % 7) * 15
        r["n_redirection"] = -1 if i % 11 == 0 else i % 3
        r[TARGET] = int(i % 3 == 0)
        rows.append(r)
    return dd.from_pandas(pd.DataFrame(rows), npartitions=3)


def test_engineered_columns_present_and_finite():
    out = engineer_features(add_group_id(_toy())).compute()
    assert set(ENGINEERED_COLS) <= set(out.columns)
    assert out[ENGINEERED_COLS].notna().all().all()
    assert (out["n_redirection_clean"] >= 0).all()
    assert out["redirection_unknown"].sum() > 0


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
