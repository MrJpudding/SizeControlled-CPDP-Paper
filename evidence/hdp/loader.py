"""Selected data-loading functions from the benchmark construction script."""

from __future__ import annotations

import numpy as np, pandas as pd

log=print

FAMILY_SCHEMA = {
    "AEEEM": {"loc": "ck_oo_numberOfLinesOfCode", "bug": "class"},
    "NASA": {"loc": "LOC_TOTAL", "bug": "Defective"},
    "PROMISE": {"loc": "loc", "bug": "bug"},
    "RELINK": {"loc": "CountLineCode", "bug": "De0ec1ive"},
    "SOFTLAB": {"loc": "total_loc", "bug": "class"},
}

BUG_ALIASES = [
    "Defective", "De0ec1ive", "bug", "bugs", "defects", "defect",
    "is_defective", "label", "class", "problems",
]

def resolve_loc_bug_columns(family: str, columns, proj: str):
    """Prefer the family-official names, then documented aliases. Never skip a file."""
    cols = list(columns)
    lower_map = {c.lower().strip(): c for c in cols}
    official = FAMILY_SCHEMA[family]
    loc_col = official["loc"] if official["loc"] in cols else None
    bug_col = official["bug"] if official["bug"] in cols else None
    if loc_col is None:
        for cand in ("loc_total", "total_loc", "ck_oo_numberoflinesofcode", "countlinecode", "loc"):
            if cand in lower_map:
                loc_col = lower_map[cand]
                break
    if loc_col is None:
        for c_low, c_orig in lower_map.items():
            if ("loc" in c_low or "line" in c_low) and not any(bad in c_low for bad in ("blank", "comment")):
                loc_col = c_orig
                break
    if bug_col is None:
        for cand in BUG_ALIASES:
            if cand.lower() in lower_map:
                bug_col = lower_map[cand.lower()]
                break
    notes = []
    if loc_col != official["loc"]:
        notes.append(f"LOC alias {loc_col!r} (official {official['loc']!r})")
    if bug_col != official["bug"]:
        notes.append(f"BUG alias {bug_col!r} (official {official['bug']!r})")
    if loc_col is None or bug_col is None:
        raise RuntimeError(f"{family}/{proj}: cannot resolve LOC/BUG columns. Columns={cols}")
    return loc_col, bug_col, notes

def maybe_repair_nasa_jm1_headers(df: pd.DataFrame, family: str, proj: str, bug_col: str):
    """JM1 in this corpus uses 0/1 in place of N/Y in header letters, and 'label' as the defect column.
    Repair in memory only; never write back to the original CSV.
    """
    if family != "NASA":
        return df, bug_col, []
    renamed = {}
    for c in df.columns:
        # Only apply the well-known 0->N, 1->Y letter substitution to ALL-CAPS NASA-style names
        # that actually contain the typo digits in letter positions.
        if c in ("label", "Defective", "LOC_TOTAL"):
            continue
        if any(ch.isdigit() for ch in c) and c.upper() == c:
            repaired = c.replace("0", "N").replace("1", "Y")
            if repaired != c:
                renamed[c] = repaired
    notes = []
    if renamed:
        df = df.rename(columns=renamed)
        notes.append("in-memory NASA typo-header repair: " + ", ".join(f"{k}->{v}" for k, v in renamed.items()))
        log(f"[!] {family}/{proj}: " + notes[-1])
    return df, bug_col, notes

NAME_CANDIDATES = {
    "name", "classname", "class_name", "file", "filename", "module",
    "entity", "version",
}

def detect_name_col(df: pd.DataFrame, loc_col: str, bug_col: str):
    for c in df.columns:
        if c in (loc_col, bug_col):
            continue
        if c.lower().strip() in NAME_CANDIDATES:
            return c
    first_col = df.columns[0]
    if first_col not in (loc_col, bug_col) and df[first_col].dtype == object:
        return first_col
    return None

def parse_binary_label(series: pd.Series) -> np.ndarray:
    if series.dtype == object or isinstance(series.dtype, pd.StringDtype):
        s = series.astype(str).str.strip().str.lower()
        num_try = pd.to_numeric(s, errors="coerce")
        if num_try.notna().mean() > 0.9:
            vals = num_try.fillna(0).to_numpy()
            uniq = set(np.unique(vals[~np.isnan(vals)]))
            return (vals == 2.0).astype(int) if uniq.issubset({1.0, 2.0}) else (vals > 0).astype(int)
        pos_set = {"1", "1.0", "true", "yes", "y", "buggy", "defective", "p", "positive", "bug"}
        return s.isin(pos_set).astype(int).to_numpy()
    vals = pd.to_numeric(series, errors="coerce").fillna(0).to_numpy()
    uniq = set(np.unique(vals[~np.isnan(vals)]))
    return (vals == 2.0).astype(int) if uniq.issubset({1.0, 2.0}) else (vals > 0).astype(int)

def extract_clean_features(df: pd.DataFrame, loc_col: str, bug_col: str, name_col=None):
    exclude = {loc_col, bug_col}
    if name_col:
        exclude.add(name_col)
    for c in df.columns:
        if c.lower().strip() in NAME_CANDIDATES or df[c].dtype == object:
            exclude.add(c)
    cand_cols = [c for c in df.columns if c not in exclude]
    num_df = df[cand_cols].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").fillna(0.0)
    valid_cols = [c for c in num_df.columns if num_df[c].nunique() > 1]
    return num_df[valid_cols], valid_cols