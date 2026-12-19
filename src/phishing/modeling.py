"""Task 3 - Models: logistic regression, decision tree, random forest, XGBoost (Dask).

* scikit-learn models run on Dask workers through the joblib "dask" backend.
* XGBoost is trained in a distributed way with xgboost.dask (DaskQuantileDMatrix).
"""
import json
import time

import dask.dataframe as dd
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import xgboost.dask  # noqa: F401  (registers xgb.dask)
from dask.distributed import get_client
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from .data import dask_joblib, load_split
from .features import TARGET
from .metrics import compute_metrics

MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest", "xgboost_dask"]


class DaskXGBClassifier(ClassifierMixin, BaseEstimator):
    """Wrap xgboost.dask as a scikit-learn style estimator (pandas/numpy in and out)."""

    def __init__(self, n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                 colsample_bytree=0.8, scale_pos_weight=1.0, n_partitions=8, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.n_partitions = n_partitions
        self.seed = seed

    def fit(self, X, y):
        client = get_client()
        Xd = dd.from_pandas(pd.DataFrame(X).reset_index(drop=True), npartitions=self.n_partitions)
        yd = dd.from_pandas(pd.Series(np.asarray(y)).reset_index(drop=True), npartitions=self.n_partitions)
        dtrain = xgb.dask.DaskQuantileDMatrix(client, Xd, yd)
        params = {
            "objective": "binary:logistic", "tree_method": "hist", "eval_metric": "logloss",
            "max_depth": self.max_depth, "eta": self.learning_rate, "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree, "scale_pos_weight": self.scale_pos_weight,
            "seed": self.seed,
        }
        out = xgb.dask.train(client, params, dtrain, num_boost_round=self.n_estimators)
        self.booster_ = out["booster"]           # plain Booster -> picklable
        self.columns_ = list(pd.DataFrame(X).columns)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.booster_.predict(xgb.DMatrix(pd.DataFrame(X)[self.columns_]))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self):
        s = self.booster_.get_score(importance_type="gain")
        v = np.array([s.get(c, 0.0) for c in self.columns_], dtype=float)
        return v / v.sum() if v.sum() else v


def make_model(name: str, cfg: dict, pos_weight: float = 1.0):
    p = dict(cfg["models"][name])
    seed = cfg["data"]["seed"]
    if name == "logistic_regression":
        return LogisticRegression(class_weight="balanced", random_state=seed, **p)
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=seed, **p)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=seed, **p)
    if name == "xgboost_dask":
        return DaskXGBClassifier(scale_pos_weight=pos_weight, seed=seed, **p)
    raise ValueError(name)


def pos_weight_of(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def load_feature_sets(cfg) -> dict:
    return json.loads((cfg["paths"]["processed_dir"] / "feature_sets.json").read_text())


def load_xy(cfg, split: str, cols: list):
    df = load_split(cfg, split, scaled=True)
    return df[cols], df[TARGET].astype(int), df["group_id"]


def train_all(cfg) -> pd.DataFrame:
    """Train every (feature set x model), save the models and the hold-out results table."""
    sets = load_feature_sets(cfg)
    mdir, models_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["models_dir"]
    thr = cfg["evaluation"]["decision_threshold"]
    rows = []
    for fs, cols in sets.items():
        Xtr, ytr, _ = load_xy(cfg, "train", cols)
        Xte, yte, _ = load_xy(cfg, "test", cols)
        for name in MODEL_NAMES:
            model = make_model(name, cfg, pos_weight_of(ytr))
            t0 = time.perf_counter()
            with dask_joblib():
                model.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            m_tr = compute_metrics(ytr, model.predict_proba(Xtr)[:, 1], thr)
            m_te = compute_metrics(yte, model.predict_proba(Xte)[:, 1], thr)
            rows.append({"feature_set": fs, "model": name, "n_features": len(cols),
                         "fit_seconds": round(fit_s, 2),
                         **{f"train_{k}": v for k, v in m_tr.items() if k in ("f1", "roc_auc")},
                         **{f"test_{k}": v for k, v in m_te.items()}})
            joblib.dump({"model": model, "columns": cols}, models_dir / f"{fs}__{name}.joblib")
            print(f"[train] {fs:<10} {name:<20} test F1={m_te['f1']:.4f} AUC={m_te['roc_auc']:.4f} ({fit_s:.1f}s)")
    res = pd.DataFrame(rows)
    res.to_csv(mdir / "holdout_results.csv", index=False)
    return res
