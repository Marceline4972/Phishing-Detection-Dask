"""Load data with Dask, build group_id and split train/test by group.

Why split by GROUP?
The dataset only has character-count columns, so ~80% of rows are duplicates of
another row's feature vector. A random split would put the same feature vector
in both train and test (leakage). We hash the raw feature vector into a
`group_id` and assign whole groups to train or test (stratified by label so both
sets have a similar phishing ratio).
"""
from contextlib import contextmanager
import logging

import dask
import dask.dataframe as dd
import joblib
import numpy as np
import pandas as pd
from dask.distributed import Client, LocalCluster, get_client

from sklearn.model_selection import StratifiedGroupKFold

from .features import RAW_COLS, TARGET


def _configure_dask_logging():
    """Suppress noisy Dask shuffle warnings and upstream Bokeh/Tornado dashboard tracebacks."""
    dask.config.set({
        "distributed.logging.distributed.shuffle._scheduler_plugin": "error",
        "distributed.logging.distributed.dashboard": "critical",
        "distributed.logging.bokeh": "critical",
        "distributed.logging.tornado.application": "critical",
        "distributed.logging.tornado.general": "critical",
    })
    levels = {
        "distributed.shuffle._scheduler_plugin": logging.ERROR,
        "distributed.dashboard": logging.CRITICAL,
        "distributed.dashboard.components.scheduler": logging.CRITICAL,
        "bokeh.util.asyncio": logging.CRITICAL,
        "bokeh.server": logging.CRITICAL,
        "bokeh.server.protocol_handler": logging.CRITICAL,
        "tornado.application": logging.CRITICAL,
        "tornado.general": logging.CRITICAL,
    }
    for logger_name, level in levels.items():
        logging.getLogger(logger_name).setLevel(level)


@contextmanager
def dask_client(
    cfg,
    *,
    n_workers: int | None = None,
    threads_per_worker: int | None = None,
    memory_limit: str | None = None,
    dashboard_address: str | None = "__default__",
):
    """Start a LocalCluster + Client with explicit memory-spill and quiet logging."""
    _configure_dask_logging()
    c = cfg["cluster"]
    dask.config.set({
        "distributed.worker.memory.target": float(c.get("memory_target", 0.60)),
        "distributed.worker.memory.spill": float(c.get("memory_spill", 0.70)),
        "distributed.worker.memory.pause": float(c.get("memory_pause", 0.80)),
        "distributed.worker.memory.terminate": float(c.get("memory_terminate", 0.95)),
    })
    dash = c.get("dashboard_address", ":8787") if dashboard_address == "__default__" else dashboard_address
    cluster = LocalCluster(
        n_workers=int(c["n_workers"] if n_workers is None else n_workers),
        threads_per_worker=int(c["threads_per_worker"] if threads_per_worker is None else threads_per_worker),
        memory_limit=c["memory_limit"] if memory_limit is None else memory_limit,
        dashboard_address=dash,
        silence_logs=logging.ERROR,
    )
    client = Client(cluster)
    if dash is not None:
        print(f"[dask] dashboard: {client.dashboard_link}")
    try:
        yield client
    finally:
        client.close()
        cluster.close()


@contextmanager
def dask_joblib():
    """Let scikit-learn estimators (n_jobs=-1) run on Dask workers."""
    try:
        get_client()
    except ValueError:  # no client yet -> run locally
        yield
        return
    with joblib.parallel_backend("dask"):
        yield


def load_raw(cfg) -> dd.DataFrame:
    ddf = dd.read_csv(cfg["paths"]["raw_csv"])
    ddf.columns = [c.strip() for c in ddf.columns]
    return ddf.repartition(npartitions=cfg["data"]["n_partitions"])


def _hash_rows(df: pd.DataFrame) -> pd.Series:
    h = pd.util.hash_pandas_object(df[RAW_COLS], index=False).values
    # Keep 63 bits so the id fits in int64 (uint64 ids behave inconsistently in
    # isin() across pandas/pyarrow versions and silently broke the split).
    h = (h & np.uint64(0x7FFFFFFFFFFFFFFF)).astype("int64")
    return pd.Series(h, index=df.index, name="group_id")


def add_group_id(ddf: dd.DataFrame) -> dd.DataFrame:
    gid = ddf.map_partitions(_hash_rows, meta=pd.Series(dtype="int64", name="group_id"))
    return ddf.assign(group_id=gid)


def _drop_groups(df: pd.DataFrame, groups: np.ndarray, keep_matching: bool) -> pd.DataFrame:
    hit = df["group_id"].isin(groups)
    return df[hit] if keep_matching else df[~hit]


def split_train_test(ddf: dd.DataFrame, test_fraction: float, seed: int):
    """Split train/test by GROUP with label stratification (StratifiedGroupKFold).

    Only two small columns (group_id, label) are pulled to the client to choose
    the test groups; row filtering itself stays lazy on Dask.
    """
    ids = ddf[["group_id", TARGET]].compute()
    n_splits = max(2, round(1 / test_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(ids, ids[TARGET], groups=ids["group_id"]))
    test_groups = ids["group_id"].iloc[test_idx].unique().astype("int64")
    # Filter inside each partition with plain pandas (robust across versions).
    train = ddf.map_partitions(_drop_groups, test_groups, False, meta=ddf._meta)
    test = ddf.map_partitions(_drop_groups, test_groups, True, meta=ddf._meta)
    # Sanity check: the test share must be close to the requested fraction.
    n_test = int(len(test_idx))
    expected = test_fraction * len(ids)
    if not 0.5 * expected <= n_test <= 1.5 * expected:
        raise RuntimeError(f"Unexpected test size {n_test} (expected about {expected:.0f}).")
    return train, test


def load_split(cfg, name: str, scaled: bool = True) -> pd.DataFrame:
    """Read a processed split (small enough to bring into pandas for training)."""
    suffix = "_scaled" if scaled else ""
    path = cfg["paths"]["processed_dir"] / f"{name}{suffix}.parquet"
    return dd.read_parquet(path).compute().reset_index(drop=True)
