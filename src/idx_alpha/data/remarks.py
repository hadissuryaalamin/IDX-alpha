"""Defensive parser for the IDX ``remarks`` special-notation code string.

``remarks`` is a fixed-width positional code (up to ~30 chars) used by IDX to flag
corporate actions, trading boards, and special notations. The full spec is not
published and codes drift over time, so this parser is **best-effort**: it extracts
only the flags we can validate and silently ignores everything else. It never raises
on an unknown or malformed code.

Observed structure (from EDA of this dataset):
- chars 0-1  : corporate-action prefix, e.g. ``CD`` (cum), ``XD`` (ex-dividend),
               ``XC``/``XB``/``XR`` (ex-cash/bonus/rights), ``--`` (none).
- char  2    : board/market marker, e.g. ``U`` (main/regular), ``M`` (a segment).
- remaining  : opaque numeric notation we do not interpret.
"""

from __future__ import annotations

import pandas as pd

# Corporate-action prefixes we are confident about. Anything else -> "none"/ignored.
_CA_EX_PREFIXES = {"XD", "XC", "XB", "XR", "XS", "XA"}  # ex-* (rights lost after this)
_CA_CUM_PREFIXES = {"CD", "CC", "CB", "CR", "CS", "CA"}  # cum-* (rights still attached)


def parse_remark(code: object) -> dict[str, object]:
    """Parse a single remarks string into a small dict of validated flags.

    Returns keys: ``ca_prefix`` (2-char str or ""), ``is_ex`` (bool),
    ``is_cum`` (bool), ``board`` (1-char str or "").
    Unknown/short/NaN inputs yield empty/False values, never an error.
    """
    out: dict[str, object] = {"ca_prefix": "", "is_ex": False, "is_cum": False, "board": ""}
    if not isinstance(code, str):
        return out
    s = code.strip()
    if len(s) < 2:
        return out
    prefix = s[:2].upper()
    if prefix in _CA_EX_PREFIXES:
        out["ca_prefix"] = prefix
        out["is_ex"] = True
    elif prefix in _CA_CUM_PREFIXES:
        out["ca_prefix"] = prefix
        out["is_cum"] = True
    # Board marker at position 2 if present and alphabetic.
    if len(s) >= 3 and s[2].isalpha():
        out["board"] = s[2].upper()
    return out


def parse_remarks(remarks: pd.Series) -> pd.DataFrame:
    """Vectorized-ish wrapper: parse a Series of remarks into a flags DataFrame.

    The result is index-aligned with ``remarks``.
    """
    parsed = [parse_remark(v) for v in remarks.tolist()]
    df = pd.DataFrame(parsed, index=remarks.index)
    df["is_ex"] = df["is_ex"].astype(bool)
    df["is_cum"] = df["is_cum"].astype(bool)
    return df
