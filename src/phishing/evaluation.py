"""Task 4 - Model evaluation (leak-free CV, calibration, error decomposition, paired tests).

1. Stratified + group cross-validation (StratifiedGroupKFold) on TRAIN:
   - Unscaled Parquet; LogisticRegression scales inside each fold via Pipeline.
   - For `selected`, redundancy-aware MI feature selection is re-fit inside each fold
     (cached in cv_cache/selected_fold_features.json for reproducibility).
2. Pick the best model by CV score (the test set is never used for selection).
3. Final evaluation on TEST + pure-vs-conflicting group error decomposition.
4. Decision-threshold analysis (based on out-of-fold predictions), applied to test.
5. Calibration & class-weighting ablation (balanced vs unweighted) + reliability curve.
6. Paired fold-level t-tests (engineered vs raw, selected vs raw).
7. Feature importance (model-based + permutation) & self-contained best_model.joblib.
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from .data import dask_joblib
from .features import ENGINEERED_COLS, RAW_COLS, TARGET
from .metrics import compute_metrics
from .modeling import (
    MODEL_NAMES,
    load_feature_sets,
    load_tuned_params,
    load_xy,
    make_model,
    pos_weight_of,
)
from .pipeline import PIPELINE_VERSION, select_features_mrmr

sns.set_theme(style="whitegrid")
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score", "log_loss"]


def _save(fig, cfg, name, rect=None):
    if rect is None and fig._suptitle is not None:
        rect = (0, 0, 1, 0.94)
    fig.tight_layout(rect=rect)
    fig.savefig(cfg["paths"]["figures_dir"] / name, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- CV
def _get_selected_fold_features(cfg, X_eng, y, groups):
    """Compute or load per-fold redundancy-aware MI features strictly inside each fold."""
    cdir = cfg["paths"]["metrics_dir"] / "cv_cache"
    cdir.mkdir(exist_ok=True)
    cache_file = cdir / "selected_fold_features.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("n_rows") == len(y) and data.get("n_splits") == cfg["evaluation"]["cv_splits"]:
            return data["folds"]

    sgkf = StratifiedGroupKFold(
        n_splits=cfg["evaluation"]["cv_splits"],
        shuffle=True,
        random_state=cfg["data"]["seed"],
    )
    top_k = cfg["features"]["top_k"]
    corr_thr = float(cfg["features"].get("corr_threshold", 0.85))
    seed = cfg["data"]["seed"]

    fold_cols = []
    for k, (tr, _) in enumerate(sgkf.split(X_eng, y, groups)):
        tr_df = X_eng.iloc[tr].copy()
        tr_df[TARGET] = y.iloc[tr].values
        sel_k, _ = select_features_mrmr(
            tr_df, ENGINEERED_COLS, TARGET, top_k=top_k, corr_threshold=corr_thr, seed=seed + k
        )
        fold_cols.append(sel_k)

    cache_file.write_text(
        json.dumps({"n_rows": len(y), "n_splits": cfg["evaluation"]["cv_splits"], "folds": fold_cols}, indent=2),
        encoding="utf-8",
    )
    return fold_cols


def cross_validate_combo(cfg, fs, cols, name, X, y, groups, params_override=None, fold_features=None):
    """CV for one (feature set, model) combination; cached so re-runs are cheap."""
    cdir = cfg["paths"]["metrics_dir"] / "cv_cache"
    cdir.mkdir(exist_ok=True)
    f_rows, f_oof = cdir / f"{fs}__{name}.csv", cdir / f"{fs}__{name}_oof.npy"
    if f_rows.exists() and f_oof.exists():
        cached = np.load(f_oof)
        if len(cached) == len(y):            # ignore stale caches from a different split
            return pd.read_csv(f_rows), cached

    sgkf = StratifiedGroupKFold(
        n_splits=cfg["evaluation"]["cv_splits"],
        shuffle=True,
        random_state=cfg["data"]["seed"],
    )
    oof = np.zeros(len(y))
    rows = []
    for k, (tr, va) in enumerate(sgkf.split(X, y, groups)):
        use_cols = fold_features[k] if fold_features is not None else cols
        Xtr_k = X.iloc[tr][use_cols]
        Xva_k = X.iloc[va][use_cols]
        model = make_model(name, cfg, pos_weight_of(y.iloc[tr]), params_override=params_override)
        with dask_joblib():
            model.fit(Xtr_k, y.iloc[tr])
        p_va = model.predict_proba(Xva_k)[:, 1]
        p_tr = model.predict_proba(Xtr_k)[:, 1]
        oof[va] = p_va
        mv = compute_metrics(y.iloc[va], p_va, cfg["evaluation"]["decision_threshold"])
        mt = compute_metrics(y.iloc[tr], p_tr, cfg["evaluation"]["decision_threshold"])
        rows.append({
            "feature_set": fs,
            "model": name,
            "fold": k,
            **{f"val_{m}": mv[m] for m in METRICS},
            "train_f1": mt["f1"],
            "train_roc_auc": mt["roc_auc"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(f_rows, index=False)
    np.save(f_oof, oof)
    return df, oof


def run_cv(cfg, time_budget=None):
    """Run CV for every combination. `time_budget` (seconds) allows resuming across runs via the cache."""
    sets = load_feature_sets(cfg)
    tuned = load_tuned_params(cfg)
    t0, done = time.time(), True

    X_eng_cache = None
    y_eng_cache = None
    g_eng_cache = None
    fold_features_selected = None

    for fs, cols in sets.items():
        if fs == "selected":
            if X_eng_cache is None:
                X_eng_cache, y_eng_cache, g_eng_cache = load_xy(cfg, "train", ENGINEERED_COLS, scaled=False)
            X, y, g = X_eng_cache, y_eng_cache, g_eng_cache
            ff = None
        else:
            X, y, g = load_xy(cfg, "train", cols, scaled=False)
            if fs == "engineered":
                X_eng_cache, y_eng_cache, g_eng_cache = X, y, g
            ff = None

        for name in MODEL_NAMES:
            oof_file = cfg["paths"]["metrics_dir"] / "cv_cache" / f"{fs}__{name}_oof.npy"
            cached = oof_file.exists() and len(np.load(oof_file, mmap_mode="r")) == len(y)
            if not cached and time_budget and time.time() - t0 > time_budget:
                done = False
                continue
            if not cached:
                if fs == "selected" and fold_features_selected is None:
                    fold_features_selected = _get_selected_fold_features(cfg, X, y, g)
                ff = fold_features_selected if fs == "selected" else None
                print(f"[cv] {fs} / {name} ...", flush=True)
            cross_validate_combo(
                cfg, fs, cols, name, X, y, g,
                params_override=tuned.get(name),
                fold_features=ff,
            )
    return done


def collect_cv(cfg):
    cdir = cfg["paths"]["metrics_dir"] / "cv_cache"
    folds = pd.concat([pd.read_csv(p) for p in sorted(cdir.glob("*__*.csv"))], ignore_index=True)
    agg = folds.groupby(["feature_set", "model"]).agg(
        **{f"val_{m}_mean": (f"val_{m}", "mean") for m in METRICS},
        **{f"val_{m}_std": (f"val_{m}", "std") for m in METRICS},
        train_f1_mean=("train_f1", "mean"),
    ).reset_index()
    agg["overfit_gap_f1"] = agg["train_f1_mean"] - agg["val_f1_mean"]
    folds.to_csv(cfg["paths"]["metrics_dir"] / "cv_folds.csv", index=False)
    agg.round(5).to_csv(cfg["paths"]["metrics_dir"] / "cv_summary.csv", index=False)
    return folds, agg


# ------------------------------------------------------------------ decision threshold
def threshold_table(y, p, grid=None):
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2) if grid is None else grid
    rows = []
    for t in grid:
        m = compute_metrics(y, p, t)
        rows.append({"threshold": float(t), **{k: m[k] for k in ("precision", "recall", "f1", "specificity")}})
    return pd.DataFrame(rows)


def pick_thresholds(y, p, recall_target):
    fine = threshold_table(y, p, np.round(np.arange(0.01, 0.991, 0.01), 2))
    thr_f1 = float(fine.loc[fine.f1.idxmax(), "threshold"])
    ok = fine[fine.recall >= recall_target]
    thr_recall = float(ok.threshold.max()) if len(ok) else float(fine.threshold.min())
    return thr_f1, thr_recall, fine


# ------------------------------------------------------------------ statistical checks
def _paired_cv_tests(folds: pd.DataFrame, model_names: list) -> dict:
    results = {}
    for m_name in model_names:
        sub = folds[folds["model"] == m_name]
        entry = {}
        for comp in ("engineered", "selected"):
            raw_f = sub[sub["feature_set"] == "raw"].sort_values("fold")
            cmp_f = sub[sub["feature_set"] == comp].sort_values("fold")
            if len(raw_f) != len(cmp_f) or len(raw_f) < 2:
                continue
            comp_res = {}
            for metric in ("val_pr_auc", "val_f1"):
                diff = cmp_f[metric].to_numpy() - raw_f[metric].to_numpy()
                t_stat, p_val = stats.ttest_rel(cmp_f[metric].to_numpy(), raw_f[metric].to_numpy())
                comp_res[metric] = {
                    "mean_diff": round(float(np.mean(diff)), 5),
                    "std_diff": round(float(np.std(diff, ddof=1)), 5),
                    "t_stat": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 5),
                }
            entry[f"{comp}_vs_raw"] = comp_res
        results[m_name] = entry
    return results


def _error_decomposition(full_test: pd.DataFrame, yte: pd.Series, p_te: np.ndarray, thr: float) -> dict:
    n_labels = full_test.groupby("group_id")[TARGET].nunique()
    pure_mask = full_test["group_id"].map(n_labels == 1).to_numpy()
    conflict_mask = ~pure_mask

    pred = (p_te >= thr).astype(int)
    pure_acc = float((pred[pure_mask] == yte.to_numpy()[pure_mask]).mean()) if pure_mask.any() else None
    conf_acc = float((pred[conflict_mask] == yte.to_numpy()[conflict_mask]).mean()) if conflict_mask.any() else None

    # Theoretical Bayes ceiling on conflicting groups & all test rows
    gc = full_test.groupby(["group_id", TARGET]).size().rename("n").reset_index()
    maj = gc.sort_values("n", ascending=False).groupby("group_id").head(1)
    test_bayes_ceiling = float(maj["n"].sum() / len(full_test))
    conf_ids = set(n_labels[n_labels > 1].index)
    maj_conf = maj[maj["group_id"].isin(conf_ids)]
    conf_bayes_ceiling = float(maj_conf["n"].sum() / max(int(conflict_mask.sum()), 1))

    # Deduplicated majority-label evaluation (1 row per unique feature vector)
    maj_label_map = maj.set_index("group_id")[TARGET]
    first_idx = full_test.drop_duplicates(subset=["group_id"]).index
    y_maj = full_test.loc[first_idx, "group_id"].map(maj_label_map).astype(int).to_numpy()
    p_maj = p_te[first_idx]
    m_dedup_maj = compute_metrics(y_maj, p_maj, thr)

    return {
        "n_test": int(len(full_test)),
        "n_pure_rows": int(pure_mask.sum()),
        "n_conflict_rows": int(conflict_mask.sum()),
        "conflict_row_share": round(float(conflict_mask.mean()), 4),
        "test_bayes_ceiling_accuracy": round(test_bayes_ceiling, 4),
        "pure_group_accuracy": round(pure_acc, 4) if pure_acc is not None else None,
        "pure_group_metrics": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in compute_metrics(yte.to_numpy()[pure_mask], p_te[pure_mask], thr).items()
        } if pure_mask.any() else {},
        "conflict_group_accuracy": round(conf_acc, 4) if conf_acc is not None else None,
        "conflict_group_bayes_ceiling": round(conf_bayes_ceiling, 4),
        "conflict_group_metrics": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in compute_metrics(yte.to_numpy()[conflict_mask], p_te[conflict_mask], thr).items()
        } if conflict_mask.any() else {},
        "deduplicated_majority_metrics": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in m_dedup_maj.items()
        },
        "n_unique_groups_test": int(len(first_idx)),
    }


def _round_metrics(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


# --------------------------------------------------------------------------- main
def run(cfg) -> dict:
    mdir, models_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["models_dir"]
    ev = cfg["evaluation"]
    if not run_cv(cfg):
        raise RuntimeError("CV not finished - run again to resume from the cache.")
    folds, cv = collect_cv(cfg)
    hold = pd.read_csv(mdir / "holdout_results.csv")
    tuned = load_tuned_params(cfg)

    # --- pick the best model by CV ---
    sel = f"val_{ev['selection_metric']}_mean"
    best = cv.sort_values(sel, ascending=False).iloc[0]
    fs, name = best["feature_set"], best["model"]
    sets = load_feature_sets(cfg)
    cols = sets[fs]
    pack = joblib.load(models_dir / f"{fs}__{name}.joblib")
    model = pack["model"]
    Xtr, ytr, _ = load_xy(cfg, "train", cols, scaled=False)
    Xte, yte, _ = load_xy(cfg, "test", cols, scaled=False)
    p_te = model.predict_proba(Xte)[:, 1]
    oof = np.load(mdir / "cv_cache" / f"{fs}__{name}_oof.npy")

    # --- thresholds (chosen on train OOF predictions, applied to test) ---
    thr_f1, thr_rec, fine = pick_thresholds(ytr, oof, ev["recall_target"])
    thr_default = ev["decision_threshold"]
    ops = {"default_0.5": thr_default, "max_f1_oof": thr_f1, f"recall>={ev['recall_target']}_oof": thr_rec}
    op_rows = []
    for label, t in ops.items():
        op_rows.append({"operating_point": label, "threshold": t, **compute_metrics(yte, p_te, t)})
    op_df = pd.DataFrame(op_rows)
    op_df.round(5).to_csv(mdir / "final_test_operating_points.csv", index=False)

    # --- de-duplicated test set (same definition as baseline for apples-to-apples) ---
    full_test = pd.read_parquet(cfg["paths"]["processed_dir"] / "test.parquet")
    uniq_idx = full_test.drop_duplicates(subset=["group_id", TARGET]).index
    m_uniq = compute_metrics(yte.loc[uniq_idx], p_te[uniq_idx], thr_default)

    # --- error decomposition (pure vs conflicting groups + majority dedup) ---
    err_decomp = _error_decomposition(full_test, yte, p_te, thr_default)

    # --- calibration & class-weighting ablation (balanced vs unweighted) ---
    model_unw = make_model(name, cfg, pos_weight=1.0, params_override=tuned.get(name), balanced=False)
    with dask_joblib():
        model_unw.fit(Xtr, ytr)
    p_te_unw = model_unw.predict_proba(Xte)[:, 1]
    m_bal_05 = compute_metrics(yte, p_te, thr_default)
    m_unw_05 = compute_metrics(yte, p_te_unw, thr_default)
    cal_df = pd.DataFrame([
        {"weighting": "balanced", "threshold": thr_default, **m_bal_05},
        {"weighting": "unweighted", "threshold": thr_default, **m_unw_05},
    ])
    cal_df.round(5).to_csv(mdir / "calibration_ablation.csv", index=False)

    # --- paired fold-level t-tests (engineered vs raw, selected vs raw) ---
    compare_families = list(dict.fromkeys([name, "xgboost_dask", "logistic_regression"]))
    paired_tests = _paired_cv_tests(folds, compare_families)

    # --- all models on test, same feature set as the best model (for ROC/PR plots) ---
    curves = {}
    for m_name in MODEL_NAMES:
        mp_pack = joblib.load(models_dir / f"{fs}__{m_name}.joblib")
        curves[m_name] = mp_pack["model"].predict_proba(full_test[mp_pack["columns"]])[:, 1]

    # ----------------------------------------------------------------- plots
    # 1) model x feature set comparison on test
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, metric in zip(ax, ["test_f1", "test_pr_auc", "test_recall"]):
        sns.barplot(data=hold, x="model", y=metric, hue="feature_set", ax=a)
        a.set_ylim(max(0, hold[metric].min() - 0.05), min(1, hold[metric].max() + 0.03))
        a.set_title(metric.replace("test_", "Test ").upper()); a.set_xlabel(""); a.tick_params(axis="x", rotation=20)
    handles, labels = ax[0].get_legend_handles_labels()
    for a in ax:
        a.get_legend().remove()
    fig.legend(handles, labels, title="feature set", loc="lower center", ncol=3, frameon=False)
    fig.text(0.5, 0.995, "Note: y-axes are truncated to show small differences", ha="center", va="top", fontsize=8)
    _save(fig, cfg, "eval_01_model_comparison.png", rect=(0, 0.1, 1, 0.97))

    # 2) ROC & PR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for m_name, p in curves.items():
        fpr, tpr, _ = roc_curve(yte, p); pr, rc, _ = precision_recall_curve(yte, p)
        a_roc = compute_metrics(yte, p)["roc_auc"]; a_pr = compute_metrics(yte, p)["pr_auc"]
        ax[0].plot(fpr, tpr, label=f"{m_name} (AUC={a_roc:.3f})")
        ax[1].plot(rc, pr, label=f"{m_name} (AP={a_pr:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(xlabel="FPR", ylabel="TPR", title=f"ROC - feature set '{fs}'")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall"); ax[0].legend(); ax[1].legend()
    _save(fig, cfg, "eval_02_roc_pr.png")

    # 3) Confusion matrices at 3 operating points
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, (label, t) in zip(ax, ops.items()):
        cm = confusion_matrix(yte, (p_te >= t).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                    xticklabels=["Legit", "Phish"], yticklabels=["Legit", "Phish"])
        a.set(xlabel="Predicted", ylabel="Actual", title=f"{label}\nthr={t:.2f}")
    fig.suptitle(f"Confusion matrix on test - {name} / {fs}", y=0.99)
    _save(fig, cfg, "eval_03_confusion_matrix.png")

    # 4) Threshold
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in ("precision", "recall", "f1"):
        ax.plot(fine.threshold, fine[c], label=c)
    ax.axvline(thr_f1, color="gray", ls="--", label=f"max F1 (thr={thr_f1:.2f})")
    ax.axvline(thr_rec, color="red", ls=":", label=f"recall>={ev['recall_target']} (thr={thr_rec:.2f})")
    ax.set(xlabel="Threshold", title="Precision/recall trade-off (out-of-fold predictions on train)"); ax.legend()
    _save(fig, cfg, "eval_04_threshold_tradeoff.png")

    # 5) CV per fold
    folds["combo"] = folds["model"] + "\n" + folds["feature_set"]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    sns.boxplot(data=folds, x="combo", y="val_f1", hue="feature_set", dodge=False, ax=ax, legend=False)
    ax.set(xlabel="", ylabel="F1 per fold", title="5-fold cross-validation (stratified + group, leak-free): F1 stability")
    ax.tick_params(axis="x", labelsize=8)
    _save(fig, cfg, "eval_05_cv_boxplot.png")

    # 6) Overfitting: train vs CV vs test
    g = cv.merge(hold[["feature_set", "model", "test_f1"]], on=["feature_set", "model"])
    g["combo"] = g["model"] + "\n" + g["feature_set"]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    x = np.arange(len(g)); w = .27
    ax.bar(x - w, g.train_f1_mean, w, label="Train F1")
    ax.bar(x, g.val_f1_mean, w, yerr=g.val_f1_std, label="CV F1 (+/- std)")
    ax.bar(x + w, g.test_f1, w, label="Test F1")
    ax.set_xticks(x); ax.set_xticklabels(g.combo, fontsize=8); ax.set_ylim(.7, .95); ax.legend()
    ax.set_title("Overfitting check: Train vs CV vs Test"); ax.grid(axis="x", visible=False)
    _save(fig, cfg, "eval_06_overfitting.png")

    # 7) Feature importance
    smp = Xte.sample(n=min(4000, len(Xte)), random_state=cfg["data"]["seed"])
    ysmp = yte.loc[smp.index]
    with dask_joblib():
        perm = permutation_importance(model, smp, ysmp, scoring="average_precision",
                                      n_repeats=5, random_state=cfg["data"]["seed"], n_jobs=1)
    imp = pd.DataFrame({
        "feature": cols,
        "permutation_pr_auc_drop": perm.importances_mean,
        "permutation_std": perm.importances_std,
    })
    if hasattr(model, "feature_importances_"):
        imp["model_importance"] = model.feature_importances_
    imp = imp.sort_values("permutation_pr_auc_drop", ascending=False)
    imp.round(5).to_csv(mdir / "feature_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    ncol = 2 if "model_importance" in imp else 1
    fig, ax = plt.subplots(1, ncol, figsize=(6.5 * ncol, 5.5))
    ax = np.atleast_1d(ax)
    ax[0].barh(top.feature, top.permutation_pr_auc_drop, xerr=top.permutation_std, color="#e34a33")
    ax[0].set_title("Permutation importance (PR-AUC drop on test)")
    if ncol == 2:
        t2 = imp.sort_values("model_importance", ascending=False).head(15).iloc[::-1]
        ax[1].barh(t2.feature, t2.model_importance, color="#2b8cbe")
        top_share = float(t2.model_importance.max())
        ax[1].set_title("Model gain (concentrated, read with care)")
        fig.text(
            0.5, 0.005,
            f"Gain puts {top_share:.0%} on one feature ({t2.feature.iloc[-1]}) because many features are highly correlated "
            "and can substitute for each other.\nUse the permutation importance on the left to judge which features matter.",
            ha="center", va="bottom", fontsize=8.5,
        )
    _save(fig, cfg, "eval_07_feature_importance.png", rect=(0, 0.09, 1, 1))

    # 8) Calibration curve & error decomposition
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    prob_true_b, prob_pred_b = calibration_curve(yte, p_te, n_bins=10, strategy="uniform")
    prob_true_u, prob_pred_u = calibration_curve(yte, p_te_unw, n_bins=10, strategy="uniform")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.9, label="Perfectly calibrated")
    ax[0].plot(prob_pred_b, prob_true_b, "o-", label=f"Balanced (Brier={m_bal_05['brier_score']:.4f})")
    ax[0].plot(prob_pred_u, prob_true_u, "s-", label=f"Unweighted (Brier={m_unw_05['brier_score']:.4f})")
    ax[0].set(xlabel="Mean predicted probability", ylabel="Fraction of positives",
              title=f"Reliability curve - {name} / {fs}")
    ax[0].legend()

    bar_labels = [
        "All test\n(model)",
        "Test Bayes\nceiling",
        "Pure-label\ngroups",
        "Conflicting\ngroups (model)",
        "Conflicting\nBayes ceiling",
        "Dedup.\n(majority)",
    ]
    bar_vals = [
        m_bal_05["accuracy"],
        err_decomp["test_bayes_ceiling_accuracy"],
        err_decomp["pure_group_accuracy"] or 0.0,
        err_decomp["conflict_group_accuracy"] or 0.0,
        err_decomp["conflict_group_bayes_ceiling"],
        err_decomp["deduplicated_majority_metrics"]["accuracy"],
    ]
    bar_colors = ["#2b8cbe", "#7bccc4", "#41ab5d", "#e34a33", "#fc9272", "#8856a7"]
    bars = ax[1].bar(bar_labels, bar_vals, color=bar_colors)
    for b, v in zip(bars, bar_vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax[1].set_ylim(0.5, 1.05)
    ax[1].set(ylabel="Accuracy", title="Error decomposition on test set")
    ax[1].tick_params(axis="x", labelsize=8)
    _save(fig, cfg, "eval_08_calibration_and_errors.png")

    # ------------------------------------------------------------------ save self-contained artifact
    joblib.dump({
        "model": model,
        "columns": cols,
        "raw_columns": RAW_COLS,
        "feature_set": fs,
        "model_name": name,
        "thresholds": ops,
        "needs_engineering": fs != "raw",
        "uses_internal_scaler": name == "logistic_regression",
        "pipeline_version": PIPELINE_VERSION,
    }, models_dir / "best_model.joblib")

    final = {
        "pipeline_version": PIPELINE_VERSION,
        "selection": {
            "metric": ev["selection_metric"],
            "feature_set": fs,
            "model": name,
            "cv_mean": round(float(best[sel]), 4),
        },
        "tuned_params": tuned,
        "test_default": _round_metrics(m_bal_05),
        "test_deduplicated_default": _round_metrics(m_uniq),
        "operating_points": op_df.round(4).to_dict("records"),
        "calibration_ablation": {
            "balanced": _round_metrics(m_bal_05),
            "unweighted": _round_metrics(m_unw_05),
        },
        "error_decomposition": err_decomp,
        "paired_cv_tests": paired_tests,
        "cv_summary_best": {
            m: [round(float(best[f"val_{m}_mean"]), 4), round(float(best[f"val_{m}_std"]), 4)]
            for m in METRICS
        },
        "overfit_gap_f1_best": round(float(best["overfit_gap_f1"]), 4),
        "n_test": int(len(yte)),
        "n_test_deduplicated": int(len(uniq_idx)),
        "top_features": imp.head(8)[["feature", "permutation_pr_auc_drop"]].round(4).to_dict("records"),
    }
    (mdir / "final_report.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(cfg, final, hold, cv)
    return final


def write_summary(cfg, final, hold, cv):
    mdir = cfg["paths"]["metrics_dir"]
    eda = json.loads((mdir / "eda_summary.json").read_text(encoding="utf-8")) if (mdir / "eda_summary.json").exists() else {}
    pre = json.loads((mdir / "preprocess_report.json").read_text(encoding="utf-8")) if (mdir / "preprocess_report.json").exists() else {}
    t = final["test_default"]
    lines = ["# Results summary (auto-generated)", ""]
    if eda:
        d = eda["duplicates"]
        lines += [
            "## Task 1 - EDA",
            f"- Size: {eda['shape'][0]:,} rows x {eda['shape'][1]} columns, missing values: {eda['missing_total']}",
            f"- Labels: {eda['label_counts']} (phishing {eda['phishing_ratio']:.1%})",
            f"- Duplicates: {d['duplicate_share']:.1%} of rows; only {d['unique_feature_vectors']:,} unique feature vectors",
        ]
        if "duplicate_share_by_class" in d:
            lines += [
                f"- Unique vectors by class: {d['unique_vectors_by_class']} "
                f"(phishing share jumps to {d['unique_phishing_share']:.1%}; "
                f"dup share {d['duplicate_share_by_class']})",
            ]
        lines += [
            f"- {d['vectors_with_conflicting_labels']:,} vectors ({d['conflict_share_of_vectors']:.1%}) carry both labels, covering {d['rows_in_conflicting_share']:.1%} of rows",
            f"- Theoretical accuracy ceiling (majority label of each vector): {eda['bayes_ceiling_accuracy']:.1%}",
            "",
        ]
    if pre:
        lines += [
            "## Task 2 - Features",
            f"- Pipeline version: `{pre.get('pipeline_version', 'v1')}`, selection: `{pre.get('selection_method', 'mi')}`",
            f"- Number of features: {pre['n_features']}",
            f"- Train/test: {pre['n_train']:,}/{pre['n_test']:,}; phishing ratio {pre['phishing_ratio_train']:.3f}/{pre['phishing_ratio_test']:.3f}; groups shared between the two sets: {pre['groups_overlap_train_test']}",
            "",
        ]
    lines += [
        "## Task 3 - Comparison on the test set (hold-out)",
        hold[[
            "feature_set", "model", "fit_seconds", "test_precision", "test_recall",
            "test_f1", "test_roc_auc", "test_pr_auc", "test_brier_score", "test_log_loss",
        ]].round(4).to_markdown(index=False),
        "",
        "## Task 4 - Cross-validation (5-fold, stratified + group, leak-free)",
        cv[[
            "feature_set", "model", "val_f1_mean", "val_f1_std", "val_pr_auc_mean",
            "val_roc_auc_mean", "val_brier_score_mean", "overfit_gap_f1",
        ]].round(4).to_markdown(index=False),
        "",
        f"**Model selected by CV**: `{final['selection']['model']}` / feature set `{final['selection']['feature_set']}`",
        "",
        f"Test (threshold 0.5): accuracy {t['accuracy']}, precision {t['precision']}, recall {t['recall']}, "
        f"F1 {t['f1']}, ROC-AUC {t['roc_auc']}, PR-AUC {t['pr_auc']}, Brier {t['brier_score']}, log-loss {t['log_loss']}",
        "",
        pd.DataFrame(final["operating_points"])[[
            "operating_point", "threshold", "precision", "recall", "f1", "accuracy",
        ]].to_markdown(index=False),
        "",
    ]

    cal = final.get("calibration_ablation", {})
    if cal:
        cal_rows = [
            {"weighting": k, **{m: v[m] for m in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score", "log_loss")}}
            for k, v in cal.items()
        ]
        lines += ["## Calibration & class-weighting ablation (test, thr=0.5)", pd.DataFrame(cal_rows).to_markdown(index=False), ""]

    ed = final.get("error_decomposition", {})
    if ed:
        lines += [
            "## Error decomposition (test set)",
            f"- Pure-label rows: {ed['n_pure_rows']:,} -> accuracy {ed['pure_group_accuracy']}",
            f"- Conflicting-label rows: {ed['n_conflict_rows']:,} ({ed['conflict_row_share']:.1%}) "
            f"-> accuracy {ed['conflict_group_accuracy']} (ceiling {ed['conflict_group_bayes_ceiling']})",
            f"- Test overall Bayes ceiling: {ed['test_bayes_ceiling_accuracy']}",
            f"- Deduplicated majority-label ({ed['n_unique_groups_test']:,} unique vectors): "
            f"acc {ed['deduplicated_majority_metrics']['accuracy']}, "
            f"bal_acc {ed['deduplicated_majority_metrics']['balanced_accuracy']}, "
            f"spec {ed['deduplicated_majority_metrics']['specificity']}",
            "",
        ]

    pt = final.get("paired_cv_tests", {})
    if pt:
        pt_rows = []
        for m_name, comps in pt.items():
            for comp_name, metrics_map in comps.items():
                for met, stats_d in metrics_map.items():
                    pt_rows.append({
                        "model": m_name, "comparison": comp_name, "metric": met,
                        **stats_d,
                    })
        if pt_rows:
            lines += ["## Paired CV t-tests (5 folds)", pd.DataFrame(pt_rows).to_markdown(index=False), ""]

    best = cv[(cv.feature_set == final["selection"]["feature_set"]) & (cv.model == final["selection"]["model"])].iloc[0]
    gap = t["f1"] - best["val_f1_mean"]
    if gap > best["val_f1_std"]:
        lines += [
            f"> Note: test F1 ({t['f1']}) is {gap:.3f} above the CV mean ({best['val_f1_mean']:.3f}, std {best['val_f1_std']:.3f}). "
            "With ~80% duplicate rows the test split has few distinct vectors, so it can be easier than average; "
            "treat the CV estimate as the more reliable figure.",
            "",
        ]
    (cfg["paths"]["metrics_dir"].parent / "summary.md").write_text("\n".join(lines), encoding="utf-8")
