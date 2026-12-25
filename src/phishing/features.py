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


RAW_COMPACT_DTYPES = {**{c: "int16" for c in RAW_COLS}, TARGET: "int8"}
RAW_COL_INDEX = {c: i for i, c in enumerate(RAW_COLS)}
ENGINEERED_COL_INDEX = {c: i for i, c in enumerate(ENGINEERED_COLS)}
_SPECIAL_IDX = np.array([RAW_COL_INDEX[c] for c in SPECIAL_COLS], dtype=np.intp)
_RARE_IDX = np.array([RAW_COL_INDEX[c] for c in RARE_COLS], dtype=np.intp)


def downcast_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Losslessly downcast raw int64 feature columns to int16 (target to int8)."""
    out = df.copy()
    for col, dtype in RAW_COMPACT_DTYPES.items():
        if col in out.columns:
            out[col] = out[col].astype(dtype)
    return out


def engineer_features_numpy(raw_arr: np.ndarray, out_dtype=np.float32) -> np.ndarray:
    """Vectorized pure-NumPy feature builder matching ENGINEERED_COLS column order.

    Eliminates pandas copy/consolidation and pd.cut overhead for high-throughput
    streaming and distributed batch inference.
    """
    arr = np.asarray(raw_arr, dtype=np.float64)
    n = arr.shape[0]
    out = np.empty((n, len(ENGINEERED_COLS)), dtype=out_dtype)
    if n == 0:
        return out

    idx = ENGINEERED_COL_INDEX
    ri = RAW_COL_INDEX

    # 1. Clean raw columns (18 cols, excluding raw sentinel n_redirection)
    for col in RAW_CLEAN_COLS:
        out[:, idx[col]] = arr[:, ri[col]]

    url_len = arr[:, ri["url_length"]]
    length_safe = np.maximum(url_len, 1.0)
    n_dots = arr[:, ri["n_dots"]]
    n_hypens = arr[:, ri["n_hypens"]]
    n_underline = arr[:, ri["n_underline"]]
    n_slash = arr[:, ri["n_slash"]]
    n_qmark = arr[:, ri["n_questionmark"]]
    n_equal = arr[:, ri["n_equal"]]
    n_at = arr[:, ri["n_at"]]
    n_and = arr[:, ri["n_and"]]
    n_percent = arr[:, ri["n_percent"]]
    n_redir = arr[:, ri["n_redirection"]]

    special_mat = arr[:, _SPECIAL_IDX]
    n_special_total = special_mat.sum(axis=1)
    n_special_rare = arr[:, _RARE_IDX].sum(axis=1)

    # 2. Derived numeric features
    out[:, idx["n_special_total"]] = n_special_total
    out[:, idx["n_special_rare"]] = n_special_rare
    out[:, idx["special_ratio"]] = n_special_total / length_safe
    out[:, idx["dots_ratio"]] = n_dots / length_safe
    out[:, idx["hyphen_ratio"]] = n_hypens / length_safe
    out[:, idx["slash_ratio"]] = n_slash / length_safe
    out[:, idx["percent_ratio"]] = n_percent / length_safe
    out[:, idx["params_ratio"]] = (n_equal + n_and) / length_safe
    out[:, idx["avg_segment_len"]] = url_len / (n_slash + 1.0)
    out[:, idx["url_length_log"]] = np.log1p(url_len)
    out[:, idx["n_special_total_log"]] = np.log1p(n_special_total)
    out[:, idx["n_redirection_clean"]] = np.maximum(n_redir, 0.0)
    out[:, idx["distinct_special_types"]] = (special_mat > 0.0).sum(axis=1)

    totals = n_special_total[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = np.where(totals > 0.0, special_mat / totals, 0.0)
        log_p = np.where(probs > 0.0, np.log2(probs), 0.0)
        entropy = -np.sum(probs * log_p, axis=1)
    out[:, idx["special_char_entropy"]] = entropy
    out[:, idx["dots_per_slash"]] = n_dots / (n_slash + 1.0)
    out[:, idx["query_complexity"]] = n_qmark + n_equal + n_and
    out[:, idx["n_dots_log"]] = np.log1p(n_dots)
    out[:, idx["n_slash_log"]] = np.log1p(n_slash)
    out[:, idx["n_hypens_log"]] = np.log1p(n_hypens)
    out[:, idx["n_equal_log"]] = np.log1p(n_equal)
    out[:, idx["n_percent_log"]] = np.log1p(n_percent)

    # 3. Binary flags
    out[:, idx["has_at"]] = (n_at > 0.0)
    out[:, idx["has_query"]] = (n_qmark > 0.0)
    out[:, idx["has_redirection"]] = (n_redir > 0.0)
    out[:, idx["has_percent"]] = (n_percent > 0.0)
    out[:, idx["has_hyphen"]] = (n_hypens > 0.0)
    out[:, idx["has_underline"]] = (n_underline > 0.0)
    out[:, idx["has_equal"]] = (n_equal > 0.0)
    out[:, idx["has_and"]] = (n_and > 0.0)
    out[:, idx["has_rare_char"]] = (n_special_rare > 0.0)
    out[:, idx["has_many_dots"]] = (n_dots >= 4.0)
    out[:, idx["redirection_unknown"]] = (n_redir < 0.0)
    out[:, idx["is_root_like"]] = (n_slash == 0.0) & (n_qmark == 0.0) & (n_equal == 0.0)

    # 4. One-hot buckets matching pd.cut(..., right=True)
    out[:, idx["length_bucket_short"]] = (url_len > -1.0) & (url_len <= 20.0)
    out[:, idx["length_bucket_medium"]] = (url_len > 20.0) & (url_len <= 40.0)
    out[:, idx["length_bucket_long"]] = (url_len > 40.0) & (url_len <= 75.0)
    out[:, idx["length_bucket_very_long"]] = (url_len > 75.0)

    out[:, idx["special_level_none"]] = (n_special_total > -1.0) & (n_special_total <= 0.0)
    out[:, idx["special_level_low"]] = (n_special_total > 0.0) & (n_special_total <= 2.0)
    out[:, idx["special_level_mid"]] = (n_special_total > 2.0) & (n_special_total <= 5.0)
    out[:, idx["special_level_high"]] = (n_special_total > 5.0)
    return out


def engineer_features_fast(df: pd.DataFrame, out_dtype=np.float32) -> np.ndarray:
    """Extract engineered features directly from a raw pandas DataFrame into a NumPy array."""
    raw_arr = df[RAW_COLS].to_numpy(dtype=np.float64, copy=False)
    return engineer_features_numpy(raw_arr, out_dtype=out_dtype)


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
