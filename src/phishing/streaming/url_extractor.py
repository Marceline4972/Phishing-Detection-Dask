"""Extract the 19 dataset-compatible lexical URL features from raw URL strings."""
import re

import pandas as pd
import requests

from ..features import RAW_COLS

_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)

# Maps dataset column names (preserving original dataset spelling) to characters.
_CHAR_MAP = {
    "n_dots": ".",
    "n_hypens": "-",
    "n_underline": "_",
    "n_slash": "/",
    "n_questionmark": "?",
    "n_equal": "=",
    "n_at": "@",
    "n_and": "&",
    "n_exclamation": "!",
    "n_space": " ",
    "n_tilde": "~",
    "n_comma": ",",
    "n_plus": "+",
    "n_asterisk": "*",
    "n_hastag": "#",
    "n_dollar": "$",
    "n_percent": "%",
}


def probe_redirections(url: str, timeout: float = 3.0) -> int:
    """Count HTTP redirects via a bounded HEAD request; returns -1 on error/non-HTTP."""
    raw = url.strip()
    if not _SCHEME_RE.match(raw):
        return -1
    try:
        resp = requests.head(raw, allow_redirects=True, timeout=timeout)
        return int(len(resp.history))
    except requests.RequestException:
        return -1


def extract_url_features(
    url: str,
    n_redirection: int | None = None,
    fetch_redirects: bool = False,
    timeout: float = 3.0,
) -> dict:
    """Convert a raw URL string into the exact 19 RAW_COLS feature dict.

    Strips leading http:// or https:// before counting characters so feature
    distributions match the training dataset convention (e.g. root domain has
    n_slash == 0 and no scheme prefix).
    """
    raw = str(url).strip()
    stripped = _SCHEME_RE.sub("", raw)

    if n_redirection is not None:
        redir = int(n_redirection)
    elif fetch_redirects:
        redir = probe_redirections(raw, timeout=timeout)
    else:
        redir = -1  # exact "unknown" sentinel the model was trained on

    feats = {"url_length": int(len(stripped))}
    for col, ch in _CHAR_MAP.items():
        feats[col] = int(stripped.count(ch))
    feats["n_redirection"] = redir
    return {col: feats[col] for col in RAW_COLS}


def extract_urls_batch(
    urls: list[str],
    fetch_redirects: bool = False,
    timeout: float = 3.0,
) -> pd.DataFrame:
    """Extract features for a batch of raw URL strings into a DataFrame."""
    rows = []
    for u in urls:
        rec = extract_url_features(u, fetch_redirects=fetch_redirects, timeout=timeout)
        rec["url"] = str(u).strip()
        rows.append(rec)
    if not rows:
        return pd.DataFrame(columns=["url"] + RAW_COLS)
    return pd.DataFrame(rows)[["url"] + RAW_COLS]
