"""Task 2 - Feature engineering (Dask).

The dataset only contains URL character-count features, so we derive:
  * totals / ratios of special characters (normalised by URL length)
  * binary flags (has @, has query, has redirect ...)
  * categorical variables (length, special-character level) -> one-hot via dask-ml
  * log1p for heavily skewed features
Note: n_redirection = -1 in ~7% of rows (sentinel value) and is handled separately.
Items from the brief such as "suspicious keywords", "domain age", "HTTPS" and
"form behaviour" CANNOT be built because the dataset has no raw URL or page
content (see README, "Limitations").
"""
import numpy as np
import pandas as pd
import dask.dataframe as dd
from dask_ml.preprocessing import DummyEncoder

TARGET = "phishing"

RAW_COLS = [
    "url_length", "n_dots", "n_hypens", "n_underline", "n_slash", "n_questionmark",
    "n_equal", "n_at", "n_and", "n_exclamation", "n_space", "n_tilde", "n_comma",
    "n_plus", "n_asterisk", "n_hastag", "n_dollar", "n_percent", "n_redirection",
]
# In engineered features, raw sentinel-bearing `n_redirection` (-1 = unknown)
# is replaced by `n_redirection_clean` + `redirection_unknown`.
RAW_CLEAN_COLS = [c for c in RAW_COLS if c != "n_redirection"]
SPECIAL_COLS = [c for c in RAW_COLS if c not in ("url_length", "n_dots", "n_redirection")]
RARE_COLS = ["n_exclamation", "n_space", "n_tilde", "n_comma", "n_plus",
             "n_asterisk", "n_hastag", "n_dollar"]

LENGTH_LABELS = ["short", "medium", "long", "very_long"]
LENGTH_BINS = [-1, 20, 40, 75, np.inf]
LEVEL_LABELS = ["none", "low", "mid", "high"]
LEVEL_BINS = [-1, 0, 2, 5, np.inf]

DERIVED_NUM = [
    "n_special_total", "n_special_rare", "special_ratio", "dots_ratio",
    "hyphen_ratio", "slash_ratio", "percent_ratio", "params_ratio",
    "avg_segment_len", "url_length_log", "n_special_total_log", "n_redirection_clean",
    "distinct_special_types", "special_char_entropy", "dots_per_slash", "query_complexity",
    "n_dots_log", "n_slash_log", "n_hypens_log", "n_equal_log", "n_percent_log",
]
FLAG_COLS = [
    "has_at", "has_query", "has_redirection", "has_percent", "has_hyphen",
    "has_underline", "has_equal", "has_and", "has_rare_char", "has_many_dots",
    "redirection_unknown", "is_root_like",
]
CATEGORICAL_COLS = ["length_bucket", "special_level"]
DUMMY_COLS = [f"{c}_{l}" for c, labels in
              (("length_bucket", LENGTH_LABELS), ("special_level", LEVEL_LABELS))
              for l in labels]

NUMERIC_TO_SCALE = list(dict.fromkeys(RAW_COLS + DERIVED_NUM))   # continuous columns -> standardised
ENGINEERED_COLS = RAW_CLEAN_COLS + DERIVED_NUM + FLAG_COLS + DUMMY_COLS
ALL_FEATURE_COLS = list(dict.fromkeys(RAW_COLS + ENGINEERED_COLS))
FEATURE_SETS = {"raw": RAW_COLS, "engineered": ENGINEERED_COLS}


def _bucket(s: pd.Series, bins, labels) -> pd.Series:
    out = pd.cut(s, bins=bins, labels=labels)
    return out.astype(pd.CategoricalDtype(labels))


def _cat_meta(name, labels):
    return pd.Series(pd.Categorical([], categories=labels), name=name)


def _special_char_entropy(df: pd.DataFrame) -> pd.Series:
    """Shannon entropy (bits) of the distribution of special character counts."""
    vals = df[SPECIAL_COLS].to_numpy(dtype="float64")
    totals = vals.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = np.where(totals > 0, vals / totals, 0.0)
        log_p = np.where(probs > 0, np.log2(probs), 0.0)
        ent = -np.sum(probs * log_p, axis=1)
    return pd.Series(ent, index=df.index, name="special_char_entropy")


def _add_shared_features(d):
    length = d["url_length"].clip(lower=1)           # avoid division by zero

    d["n_special_total"] = d[SPECIAL_COLS].sum(axis=1)
    d["n_special_rare"] = d[RARE_COLS].sum(axis=1)
    d["special_ratio"] = d["n_special_total"] / length
    d["dots_ratio"] = d["n_dots"] / length
    d["hyphen_ratio"] = d["n_hypens"] / length
    d["slash_ratio"] = d["n_slash"] / length
    d["percent_ratio"] = d["n_percent"] / length
    d["params_ratio"] = (d["n_equal"] + d["n_and"]) / length
    d["avg_segment_len"] = d["url_length"] / (d["n_slash"] + 1)
    d["url_length_log"] = np.log1p(d["url_length"])
    d["n_special_total_log"] = np.log1p(d["n_special_total"])

    # Structural & heavy-tail log1p features
    d["distinct_special_types"] = (d[SPECIAL_COLS] > 0).sum(axis=1).astype("int8")
    d["dots_per_slash"] = d["n_dots"] / (d["n_slash"] + 1)
    d["query_complexity"] = d["n_questionmark"] + d["n_equal"] + d["n_and"]
    d["n_dots_log"] = np.log1p(d["n_dots"])
    d["n_slash_log"] = np.log1p(d["n_slash"])
    d["n_hypens_log"] = np.log1p(d["n_hypens"])
    d["n_equal_log"] = np.log1p(d["n_equal"])
    d["n_percent_log"] = np.log1p(d["n_percent"])

    # n_redirection can be -1 (an "unknown" code) -> separate flag + cleaned copy
    d["redirection_unknown"] = (d["n_redirection"] < 0).astype("int8")
    d["n_redirection_clean"] = d["n_redirection"].clip(lower=0)

    d["has_at"] = (d["n_at"] > 0).astype("int8")
    d["has_query"] = (d["n_questionmark"] > 0).astype("int8")
    d["has_redirection"] = (d["n_redirection"] > 0).astype("int8")
    d["has_percent"] = (d["n_percent"] > 0).astype("int8")
    d["has_hyphen"] = (d["n_hypens"] > 0).astype("int8")
    d["has_underline"] = (d["n_underline"] > 0).astype("int8")
    d["has_equal"] = (d["n_equal"] > 0).astype("int8")
    d["has_and"] = (d["n_and"] > 0).astype("int8")
    d["has_rare_char"] = (d["n_special_rare"] > 0).astype("int8")
    d["has_many_dots"] = (d["n_dots"] >= 4).astype("int8")
    d["is_root_like"] = ((d["n_slash"] == 0) & (d["n_questionmark"] == 0) & (d["n_equal"] == 0)).astype("int8")
    return d


def engineer_features_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """Create the exact same engineered features on a pandas DataFrame (for streaming/serving)."""
    d = _add_shared_features(df.copy())
    d["special_char_entropy"] = _special_char_entropy(d)
    len_cat = _bucket(d["url_length"], LENGTH_BINS, LENGTH_LABELS)
    spec_cat = _bucket(d["n_special_total"], LEVEL_BINS, LEVEL_LABELS)
    for label in LENGTH_LABELS:
        d[f"length_bucket_{label}"] = (len_cat == label).astype("int8")
    for label in LEVEL_LABELS:
        d[f"special_level_{label}"] = (spec_cat == label).astype("int8")
    return d


def engineer_features(ddf: dd.DataFrame) -> dd.DataFrame:
    """Create new features + one-hot encoding (dask-ml DummyEncoder). Fully lazy."""
    d = _add_shared_features(ddf.copy())
    d["special_char_entropy"] = d.map_partitions(
        _special_char_entropy, meta=pd.Series(dtype="float64", name="special_char_entropy"))

    d["length_bucket"] = d["url_length"].map_partitions(
        _bucket, LENGTH_BINS, LENGTH_LABELS, meta=_cat_meta("length_bucket", LENGTH_LABELS))
    d["special_level"] = d["n_special_total"].map_partitions(
        _bucket, LEVEL_BINS, LEVEL_LABELS, meta=_cat_meta("special_level", LEVEL_LABELS))

    # Encode categorical variables -> one-hot (categories are known up front)
    d = DummyEncoder(columns=CATEGORICAL_COLS).fit_transform(d)
    for col in DUMMY_COLS:                           # make sure every column exists and is numeric
        d[col] = d[col].astype("int8")
    return d
