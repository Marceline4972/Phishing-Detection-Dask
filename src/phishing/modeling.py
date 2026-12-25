"""Task 3 - Models: logistic regression, decision tree, random forest, XGBoost (Dask).

* LogisticRegression is wrapped in an sklearn Pipeline(StandardScaler, LogisticRegression)
  so feature scaling is always fitted strictly inside each training fold (no CV leakage).
* Tree models consume unscaled features directly.
* scikit-learn models run on Dask workers through the joblib "dask" backend.
* XGBoost is trained in a distributed way with xgboost.dask (DaskQuantileDMatrix).
* Optional compact group-CV hyperparameter tuning runs on train before final training.
"""
import inspect
import json
import time

import dask.dataframe as dd
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import xgboost.dask  # noqa: F401  (registers xgb.dask)
from dask.distributed import get_client
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import dask_joblib, load_split
from .features import TARGET
from .metrics import compute_metrics

MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest", "xgboost_dask"]


def _scatter_to_dask(client, obj, npartitions: int):
    """Scatter a pandas DataFrame/Series to workers before building a Dask object.

    Avoids embedding large raw data inside the serialized task graph
    (which triggers `UserWarning: Sending large graph of size ... MiB`).
    """
    n_parts = max(1, min(int(npartitions), len(obj)))
    slices = [part for part in np.array_split(np.arange(len(obj)), n_parts) if len(part) > 0]
    parts = [obj.iloc[idx].reset_index(drop=True) for idx in slices]
    futures = client.scatter(parts, broadcast=False)
    return dd.from_delayed(futures, meta=obj.iloc[:0].reset_index(drop=True))


class DaskXGBClassifier(ClassifierMixin, BaseEstimator):
    """Wrap xgboost.dask as a scikit-learn style estimator (Dask or pandas/numpy in)."""

    def __init__(
        self,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1.0,
        reg_lambda=1.0,
        reg_alpha=0.0,
        scale_pos_weight=1.0,
        n_partitions=8,
        seed=42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.scale_pos_weight = scale_pos_weight
        self.n_partitions = n_partitions
        self.seed = seed

    def fit(self, X, y):
        client = get_client()
        if isinstance(X, dd.DataFrame):
            Xd = X
            cols = list(X.columns)
        else:
            Xdf = pd.DataFrame(X).reset_index(drop=True)
            cols = list(Xdf.columns)
            Xd = _scatter_to_dask(client, Xdf, self.n_partitions)

        if isinstance(y, dd.Series):
            yd = y
        else:
            ys = pd.Series(np.asarray(y)).reset_index(drop=True)
            yd = _scatter_to_dask(client, ys, self.n_partitions)

        dtrain = xgb.dask.DaskQuantileDMatrix(client, Xd, yd)
        params = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "eval_metric": "logloss",
            "verbosity": 0,
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "scale_pos_weight": self.scale_pos_weight,
            "seed": self.seed,
        }
        out = xgb.dask.train(client, params, dtrain, num_boost_round=self.n_estimators)
        self.booster_ = out["booster"]           # plain Booster -> picklable
        self.columns_ = cols
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        Xdf = X[self.columns_] if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns_)
        p = self.booster_.predict(xgb.DMatrix(Xdf))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self):
        s = self.booster_.get_score(importance_type="gain")
        v = np.array([s.get(c, 0.0) for c in self.columns_], dtype=float)
        return v / v.sum() if v.sum() else v


def make_model(
    name: str,
    cfg: dict,
    pos_weight: float = 1.0,
    params_override: dict | None = None,
    balanced: bool = True,
):
    p = dict(cfg["models"][name])
    if params_override:
        p.update(params_override)
    seed = cfg["data"]["seed"]
    cw = "balanced" if balanced else None
    if name == "logistic_regression":
        lr_params = inspect.signature(LogisticRegression).parameters
        if "alpha" in lr_params:
            if "C" in p and "alpha" not in p:
                p["alpha"] = 1.0 / p.pop("C")
        else:
            if "alpha" in p and "C" not in p:
                p["C"] = 1.0 / p.pop("alpha")
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight=cw, random_state=seed, **p),
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=seed, **p)
    if name == "random_forest":
        cw_rf = "balanced_subsample" if balanced else None
        return RandomForestClassifier(class_weight=cw_rf, n_jobs=-1, random_state=seed, **p)
    if name == "xgboost_dask":
        return DaskXGBClassifier(
            scale_pos_weight=pos_weight if balanced else 1.0,
            n_partitions=cfg["data"]["n_partitions"],
            seed=seed,
            **p,
        )
    raise ValueError(name)


def pos_weight_of(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def load_feature_sets(cfg) -> dict:
    return json.loads((cfg["paths"]["processed_dir"] / "feature_sets.json").read_text(encoding="utf-8"))


def load_tuned_params(cfg) -> dict:
    path = cfg["paths"]["metrics_dir"] / "tuned_params.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_xy(cfg, split: str, cols: list, scaled: bool = False):
    """Load split features/target/group_id (defaults to unscaled Parquet)."""
    df = load_split(cfg, split, scaled=scaled)
    return df[cols], df[TARGET].astype(int), df["group_id"]


def tune_models(cfg) -> dict:
    """Compact StratifiedGroupKFold tuning on TRAIN for each model family."""
    tcfg = cfg.get("tuning", {})
    if not tcfg.get("enabled", False):
        return {}

    mdir = cfg["paths"]["metrics_dir"]
    fs = tcfg.get("feature_set", "engineered")
    cv_splits = int(tcfg.get("cv_splits", 3))
    metric = cfg["evaluation"]["selection_metric"]
    thr = cfg["evaluation"]["decision_threshold"]
    cols = load_feature_sets(cfg)[fs]
    X, y, groups = load_xy(cfg, "train", cols, scaled=False)
    sgkf = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=cfg["data"]["seed"])
    folds = list(sgkf.split(X, y, groups))

    trial_rows = []
    best_params = {}
    for name in MODEL_NAMES:
        candidates = tcfg.get("grids", {}).get(name, [{}])
        best_score = -np.inf
        best_cfg = {}
        for idx, override in enumerate(candidates):
            t0 = time.perf_counter()
            val_scores, val_f1s, val_aucs, val_briers, train_f1s = [], [], [], [], []
            for tr, va in folds:
                model = make_model(name, cfg, pos_weight_of(y.iloc[tr]), params_override=override)
                with dask_joblib():
                    model.fit(X.iloc[tr], y.iloc[tr])
                p_va = model.predict_proba(X.iloc[va])[:, 1]
                p_tr = model.predict_proba(X.iloc[tr])[:, 1]
                mv = compute_metrics(y.iloc[va], p_va, thr)
                mt = compute_metrics(y.iloc[tr], p_tr, thr)
                val_scores.append(mv[metric])
                val_f1s.append(mv["f1"])
                val_aucs.append(mv["roc_auc"])
                val_briers.append(mv["brier_score"])
                train_f1s.append(mt["f1"])
            mean_score = float(np.mean(val_scores))
            elapsed = time.perf_counter() - t0
            trial_rows.append({
                "model": name,
                "trial": idx,
                "feature_set": fs,
                "params": json.dumps(override, sort_keys=True),
                f"val_{metric}_mean": round(mean_score, 5),
                f"val_{metric}_std": round(float(np.std(val_scores, ddof=1)), 5) if len(val_scores) > 1 else 0.0,
                "val_f1_mean": round(float(np.mean(val_f1s)), 5),
                "val_roc_auc_mean": round(float(np.mean(val_aucs)), 5),
                "val_brier_score_mean": round(float(np.mean(val_briers)), 5),
                "train_f1_mean": round(float(np.mean(train_f1s)), 5),
                "overfit_gap_f1": round(float(np.mean(train_f1s) - np.mean(val_f1s)), 5),
                "seconds": round(elapsed, 2),
            })
            if mean_score > best_score:
                best_score = mean_score
                best_cfg = dict(override)
        best_params[name] = best_cfg
        print(f"[tune] {name:<20} best val_{metric}={best_score:.4f} params={best_cfg}", flush=True)

    pd.DataFrame(trial_rows).to_csv(mdir / "tuning_results.csv", index=False)
    (mdir / "tuned_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    return best_params


def train_all(cfg) -> pd.DataFrame:
    """Optionally tune, then train every (feature set x model) and save hold-out results."""
    mdir, models_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["models_dir"]
    thr = cfg["evaluation"]["decision_threshold"]

    tuned = tune_models(cfg) if cfg.get("tuning", {}).get("enabled", False) else load_tuned_params(cfg)
    sets = load_feature_sets(cfg)
    rows = []
    for fs, cols in sets.items():
        Xtr, ytr, _ = load_xy(cfg, "train", cols, scaled=False)
        Xte, yte, _ = load_xy(cfg, "test", cols, scaled=False)
        for name in MODEL_NAMES:
            model = make_model(name, cfg, pos_weight_of(ytr), params_override=tuned.get(name))
            t0 = time.perf_counter()
            with dask_joblib():
                model.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            m_tr = compute_metrics(ytr, model.predict_proba(Xtr)[:, 1], thr)
            m_te = compute_metrics(yte, model.predict_proba(Xte)[:, 1], thr)
            rows.append({
                "feature_set": fs,
                "model": name,
                "n_features": len(cols),
                "fit_seconds": round(fit_s, 2),
                **{f"train_{k}": v for k, v in m_tr.items() if k in ("f1", "roc_auc")},
                **{f"test_{k}": v for k, v in m_te.items()},
            })
            joblib.dump({"model": model, "columns": cols}, models_dir / f"{fs}__{name}.joblib")
            print(
                f"[train] {fs:<10} {name:<20} test F1={m_te['f1']:.4f} "
                f"AUC={m_te['roc_auc']:.4f} Brier={m_te['brier_score']:.4f} ({fit_s:.1f}s)"
            )
    res = pd.DataFrame(rows)
    res.to_csv(mdir / "holdout_results.csv", index=False)
    return res
