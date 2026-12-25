"""Task 1 - Exploratory data analysis (EDA) with Dask DataFrame.

Heavy computations (describe, corr, groupby...) run on Dask; only the small
aggregated results are brought into pandas for plotting.
"""
import json
import time

import dask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import load_raw
from .features import RAW_COLS, TARGET

sns.set_theme(style="whitegrid")
PALETTE = {0: "#2b8cbe", 1: "#e34a33"}
LABELS = {0: "Legitimate", 1: "Phishing"}
CLASS_ORDER = ["Legitimate", "Phishing"]
CLASS_COLORS = {"Legitimate": PALETTE[0], "Phishing": PALETTE[1]}


def _save(fig, cfg, name):
    path = cfg["paths"]["figures_dir"] / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def run(cfg) -> dict:
    t0 = time.perf_counter()
    out = {}
    mdir = cfg["paths"]["metrics_dir"]
    ddf = load_raw(cfg).persist()

    # ---- 1. Data structure ---------------------------------------------------
    n_rows = len(ddf)
    missing = ddf.isna().sum().compute()
    out["shape"] = [int(n_rows), int(len(ddf.columns))]
    out["npartitions"] = int(ddf.npartitions)
    out["memory_mb"] = round(float(ddf.memory_usage(deep=True).sum().compute()) / 1e6, 2)
    out["dtypes"] = {c: str(t) for c, t in ddf.dtypes.items()}
    out["missing_total"] = int(missing.sum())
    neg = (ddf[RAW_COLS] < 0).sum().compute()
    out["negative_values"] = {k: int(v) for k, v in neg[neg > 0].items()}   # n_redirection = -1 (sentinel)
    sentinel = ddf[ddf["n_redirection"] < 0].groupby(TARGET).size().compute()
    out["redirection_minus1_by_class"] = {LABELS[int(k)]: int(v) for k, v in sentinel.items()}

    # ---- 2. Label distribution -----------------------------------------------
    counts = ddf[TARGET].value_counts().compute().sort_index()
    out["label_counts"] = {LABELS[int(k)]: int(v) for k, v in counts.items()}
    out["phishing_ratio"] = round(float(counts[1] / counts.sum()), 4)

    # ---- 3. Descriptive statistics + differences by class --------------------
    # Batch quantile and zero-share computations into a single Dask graph.
    desc = ddf[RAW_COLS].describe().compute().T
    try:
        q99, zshare = dask.compute(ddf[RAW_COLS].quantile(0.99), (ddf[RAW_COLS] == 0).mean())
        desc["p99"] = q99.reindex(RAW_COLS).astype(float).values
    except Exception:
        res = dask.compute(*[ddf[c].quantile(0.99) for c in RAW_COLS], (ddf[RAW_COLS] == 0).mean())
        desc["p99"] = [float(x) for x in res[:-1]]
        zshare = res[-1]
    desc["zero_share"] = zshare.reindex(RAW_COLS).astype(float).values
    desc.round(4).to_csv(mdir / "eda_describe.csv")

    outlier_cols = ["url_length", "n_percent", "n_asterisk", "n_slash", "n_dots"]
    above_p99 = dask.compute(*[(ddf[c] > float(desc.loc[c, "p99"])).mean() for c in outlier_cols])
    out["outliers"] = {
        c: {
            "p99": round(float(desc.loc[c, "p99"]), 4),
            "max": round(float(desc.loc[c, "max"]), 4),
            "share_above_p99": round(float(sh), 5),
        }
        for c, sh in zip(outlier_cols, above_p99)
    }

    by_class = ddf.groupby(TARGET)[RAW_COLS].mean().compute().T
    by_class.columns = [LABELS[int(c)] for c in by_class.columns]
    by_class["ratio_phish_over_legit"] = by_class["Phishing"] / by_class["Legitimate"].replace(0, np.nan)
    by_class.round(4).to_csv(mdir / "eda_mean_by_class.csv")

    # ---- 4. Duplicates & conflicting labels (key finding) --------------------
    g = ddf.groupby(RAW_COLS + [TARGET]).size().compute().rename("n").reset_index()
    per_vec = g.groupby(RAW_COLS).agg(n=("n", "sum"), n_labels=(TARGET, "nunique")).reset_index()
    n_unique = len(per_vec)
    conflicting = per_vec[per_vec.n_labels > 1]
    n_unique_legit = int((g[TARGET] == 0).sum())
    n_unique_phish = int((g[TARGET] == 1).sum())
    n_rows_legit = int(counts[0])
    n_rows_phish = int(counts[1])
    out["duplicates"] = {
        "unique_feature_vectors": int(n_unique),
        "duplicate_rows": int(n_rows - n_unique),
        "duplicate_share": round(float(1 - n_unique / n_rows), 4),
        "vectors_with_conflicting_labels": int(len(conflicting)),
        "conflict_share_of_vectors": round(float(len(conflicting) / n_unique), 4),
        "rows_in_conflicting_vectors": int(conflicting.n.sum()),
        "rows_in_conflicting_share": round(float(conflicting.n.sum() / n_rows), 4),
        "unique_vectors_by_class": {"Legitimate": n_unique_legit, "Phishing": n_unique_phish},
        "unique_phishing_share": round(float(n_unique_phish / (n_unique_legit + n_unique_phish)), 4),
        "duplicate_share_by_class": {
            "Legitimate": round(float(1 - n_unique_legit / max(n_rows_legit, 1)), 4),
            "Phishing": round(float(1 - n_unique_phish / max(n_rows_phish, 1)), 4),
        },
    }
    # Accuracy ceiling: predict the majority label of each feature vector
    maj = g.sort_values("n", ascending=False).groupby(RAW_COLS).head(1)
    out["bayes_ceiling_accuracy"] = round(float(maj.n.sum() / n_rows), 4)

    # ---- 5. Correlation ------------------------------------------------------
    corr = ddf[RAW_COLS + [TARGET]].corr().compute()
    corr.round(4).to_csv(mdir / "eda_correlation.csv")
    out["top_corr_with_target"] = (corr[TARGET].drop(TARGET).sort_values(
        key=np.abs, ascending=False).head(8).round(4).to_dict())

    # ---- 6. Plots ------------------------------------------------------------
    sample = ddf.sample(frac=0.3, random_state=cfg["data"]["seed"]).compute()
    sample["Class"] = sample[TARGET].map(LABELS)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    c = counts.rename(index=LABELS)
    ax[0].bar(c.index, c.values, color=[PALETTE[0], PALETTE[1]])
    for i, v in enumerate(c.values):
        ax[0].text(i, v, f"{v:,}\n({v / c.sum():.1%})", ha="center", va="bottom")
    ax[0].set_title("Label distribution"); ax[0].set_ylim(0, c.max() * 1.2)
    d = out["duplicates"]
    ax[1].bar(["Unique feature vectors", "Duplicate rows"], [d["unique_feature_vectors"], d["duplicate_rows"]],
              color=["#66c2a5", "#fc8d62"])
    ax[1].set_title(f"Duplicates: {d['duplicate_share']:.0%} of rows\n{d['conflict_share_of_vectors']:.1%} of vectors have conflicting labels")
    _save(fig, cfg, "eda_01_label_and_duplicates.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k in (0, 1):
        ax[0].hist(np.log1p(sample.loc[sample[TARGET] == k, "url_length"]), bins=50,
                   alpha=.6, color=PALETTE[k], label=LABELS[k], density=True)
    ax[0].set_xlabel("log1p(url_length)"); ax[0].set_title("URL length distribution by class"); ax[0].legend()
    sns.boxplot(data=sample, x="Class", y=np.log1p(sample["url_length"]), order=CLASS_ORDER,
                hue="Class", hue_order=CLASS_ORDER, palette=CLASS_COLORS, legend=False, ax=ax[1])
    ax[1].set_ylabel("log1p(url_length)"); ax[1].set_title("URL length boxplot")
    _save(fig, cfg, "eda_02_url_length.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax, cbar_kws={"shrink": .7})
    ax.set_title("Correlation matrix (Pearson)")
    _save(fig, cfg, "eda_03_correlation.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    bc = by_class[["Legitimate", "Phishing"]]
    bc.plot.barh(ax=ax, color=[PALETTE[0], PALETTE[1]], logx=True)
    ax.set_title("Mean value of each feature by class (log axis)")
    _save(fig, cfg, "eda_04_mean_by_class.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    desc["zero_share"].sort_values().plot.barh(ax=ax, color="#8da0cb")
    ax.set_title("Share of zero values per feature (very sparse data)")
    _save(fig, cfg, "eda_05_zero_share.png")

    top = list(out["top_corr_with_target"])[:4]
    zero_share = desc["zero_share"]
    fig, ax = plt.subplots(1, len(top), figsize=(4 * len(top), 3.8))
    for a, col in zip(np.atleast_1d(ax), top):
        if zero_share[col] < 0.8:
            # dense feature: a boxplot is informative
            sns.boxplot(data=sample, x="Class", y=np.log1p(sample[col]), order=CLASS_ORDER,
                        hue="Class", hue_order=CLASS_ORDER, palette=CLASS_COLORS, legend=False, ax=a)
            a.set_title(col); a.set_ylabel("log1p")
        else:
            # sparse feature (mostly zeros): a boxplot collapses to 0, so show how often it is non-zero
            nz = (ddf[col] > 0).groupby(ddf[TARGET]).mean().compute()
            vals = [float(nz[0]), float(nz[1])]
            a.bar(CLASS_ORDER, vals, color=[CLASS_COLORS[c] for c in CLASS_ORDER])
            for i, v in enumerate(vals):
                a.text(i, v, f"{v:.1%}", ha="center", va="bottom")
            a.set_ylim(0, max(vals) * 1.25)
            a.set_title(f"{col}: share of URLs with {col} > 0")
            a.set_ylabel("share of URLs")
            out.setdefault("nonzero_share_by_class", {})[col] = {"Legitimate": round(vals[0], 4), "Phishing": round(vals[1], 4)}
    _save(fig, cfg, "eda_06_top_features.png")

    out["eda_seconds"] = round(time.perf_counter() - t0, 2)
    (mdir / "eda_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
