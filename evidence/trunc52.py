"""Strictly offline verification, truncation-stratified statistics, and table builder (v52).

Does NOT import torch, scikit-learn, or subprocess, and does NOT access external
caches, source code, or network resources. Reads only bundled anonymized files:
  - trunc52_protocol.txt
  - trunc52_meta.json
  - trunc52_pairs.csv
  - ablation51_pairs.csv

Independently rebuilds:
  - trunc52_coverage.csv         (100 rows: 4 scopes x 5 models x 5 patterns)
  - trunc52_strata_cells.csv     (360 rows: 3 external scopes x 5 models x 3 strata x 2 heads x 4 conditions)
  - trunc52_strata_contrasts.csv (180 rows: 3 external scopes x 5 models x 3 strata x 2 heads x 2 contrasts)
  - trunc52_shared_support.csv   (8 rows: 2 shared-untruncated sets x 4 scopes)
  - trunc52_shared_results.csv   (54 rows: 3 external scopes x [5+4] models x 2 heads)
  - ../generated/trunc52.tex     (compact manuscript table for Section VI-C)

Run from source/evidence/:
    python -X utf8 -B trunc52.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
REPS = 50000
MIN_REPOS_CI = 8

MODELS = [
    ("codet5p_110m_emb", "CodeT5+"),
    ("jina_code_v2", "Jina-Code-v2"),
    ("qwen25_coder_1_5b", "Qwen 1.5B"),
    ("qwen25_coder_3b", "Qwen 3B"),
    ("starcoder2_3b", "StarCoder2-3B"),
]
MODEL_KEYS = [m[0] for m in MODELS]
MODEL_LABELS = dict(MODELS)
NON_CODET5_MODELS = [m[0] for m in MODELS if m[0] != "codet5p_110m_emb"]

HEADS = [("linear", "Linear"), ("mlp", "MLP")]
CONDS = ["base", "r_only", "p_only", "rp"]
PATTERNS = ["neither", "touched_only", "control_only", "both", "single_side"]
STRATA = ["neither", "single_side", "both"]
ALL_SCOPES = ["dev21", "H1", "H2", "Pooled"]
EXT_SCOPES = ["Pooled", "H2", "H1"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_win(sb: np.ndarray, sc: np.ndarray) -> np.ndarray:
    diff = sb - sc
    return np.where(diff > 1e-12, 1.0, np.where(diff < -1e-12, 0.0, 0.5))


def pure_python_pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy)


def safe_pearson(log_sloc: np.ndarray, scores: np.ndarray) -> tuple[float, float, str]:
    n = len(log_sloc)
    if n == 0:
        return math.nan, math.nan, "not_computed_zero_sample"
    if n < 3:
        return math.nan, math.nan, "not_computed_insufficient_n_files_lt_3"
    if float(np.std(log_sloc)) <= 0.0 or float(np.std(scores)) <= 0.0:
        return math.nan, math.nan, "not_computed_zero_variance"
    r_np = float(np.corrcoef(log_sloc, scores)[0, 1])
    r_py = pure_python_pearson(log_sloc.tolist(), scores.tolist())
    assert abs(r_np - r_py) < 1e-13, (r_np, r_py)
    return r_np, r_np * r_np, "ok"


def sample_status_flag(n_pairs: int, n_repos: int) -> str:
    if n_pairs == 0:
        return "zero_sample"
    if n_repos < MIN_REPOS_CI:
        return "low_repo_k_lt_8"
    return "ok_k_ge_8"


def repo_means(frame: pd.DataFrame, values: np.ndarray, repos_sorted: list[str]) -> np.ndarray:
    s = pd.Series(values, index=frame.index)
    grp = s.groupby(frame["repo"]).mean()
    return grp.reindex(repos_sorted).to_numpy(dtype=np.float64)


def bootstrap_ci_if_eligible(
    repo_vals: np.ndarray,
    draw_idx: np.ndarray | None,
    n_pairs: int,
    n_repos: int,
) -> tuple[float, float, float, str]:
    if n_pairs == 0 or n_repos == 0:
        return math.nan, math.nan, math.nan, "not_computed_zero_sample"
    est = float(np.mean(repo_vals))
    if n_repos < MIN_REPOS_CI or draw_idx is None:
        return est, math.nan, math.nan, "not_computed_k_lt_8"
    boot = repo_vals[draw_idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return est, float(lo), float(hi), "computed_50k_seed42"


def sloc_stats(frame: pd.DataFrame) -> tuple[float, float, float]:
    if len(frame) == 0:
        return math.nan, math.nan, math.nan
    arr = np.concatenate([frame["sloc_buggy"].to_numpy(dtype=np.float64), frame["sloc_clean"].to_numpy(dtype=np.float64)])
    return float(np.min(arr)), float(np.median(arr)), float(np.max(arr))


def fmt_pp(val: float) -> str:
    if abs(val) < 1e-12:
        return "0.00"
    s = f"{100.0 * val:+.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def fmt_r(val: float) -> str:
    if math.isnan(val):
        return "---"
    if abs(val) < 1e-12:
        return "0.000"
    s = f"{val:+.3f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def fmt_ci_pp(val: float, lo: float, hi: float) -> str:
    if math.isnan(val):
        return "---"
    if math.isnan(lo) or math.isnan(hi):
        return f"{fmt_pp(val)} (n/a)"
    return f"{fmt_pp(val)} [{fmt_pp(lo)}, {fmt_pp(hi)}]"


def build_table_tex(
    cov_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    shared_sup_df: pd.DataFrame,
    shared_res_df: pd.DataFrame,
    out_tex: Path,
) -> None:
    """Build compact two-panel manuscript table summarizing Pooled-24 truncation stratification."""
    c_p = cells_df[cells_df["scope"] == "Pooled"].set_index(["model", "stratum", "head", "condition"])
    ct_p = contrasts_df[contrasts_df["scope"] == "Pooled"].set_index(["model", "stratum", "head", "contrast"])

    sh5_sup = shared_sup_df[(shared_sup_df["shared_set"] == "all5_shared_untruncated") & (shared_sup_df["scope"] == "Pooled")].iloc[0]
    sh4_sup = shared_sup_df[(shared_sup_df["shared_set"] == "non_codet5_4_shared_untruncated") & (shared_sup_df["scope"] == "Pooled")].iloc[0]
    sh4_res = shared_res_df[(shared_res_df["shared_set"] == "non_codet5_4_shared_untruncated") & (shared_res_df["scope"] == "Pooled")].set_index(["model", "head"])

    lines: list[str] = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Post-hoc pairwise truncation stratification on Pooled-24 (240 pairs, 24 repositories) using the common $2\times 2$ ablation rerun scores across the five frozen single-prefix caches. Equal-repository accuracies, MLP $R{+}P{-}\text{Base}$ paired shifts (pp, 50,000-draw seed-42 repo bootstrap 95\% CIs only when $K\ge 8$), and Linear concatenated file-level signed Pearson $r$ against full-file $\log\text{SLOC}$.}",
        r"\label{t:trunc52}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}llcrccccc@{}}",
        r"\toprule",
        r"\textbf{Encoder (limit)} & \textbf{Stratum} & \textbf{Pairs (Sh/Lg)} & \textbf{$K$} & \textbf{SLOC} & \textbf{Lin Base / $R{+}P$} & \textbf{MLP Base / $R{+}P$} & \textbf{MLP $R{+}P{-}$Base (pp)} & \textbf{Lin $r$: Base $\to$ $R{+}P$} \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textbf{Panel A. Per-backbone three-stratum partition on Pooled-24 (neither / single-side / both truncated)}} \\",
        r"\midrule",
    ]

    lim_map = {
        "codet5p_110m_emb": "CodeT5+ (512)",
        "jina_code_v2": "Jina-v2 (4096)",
        "qwen25_coder_1_5b": "Qwen 1.5B (2048)",
        "qwen25_coder_3b": "Qwen 3B (2048)",
        "starcoder2_3b": "StarCoder2 (2048)",
    }
    st_lab = {"neither": "Neither", "single_side": "Single", "both": "Both"}

    for m_idx, (m_key, _) in enumerate(MODELS):
        if m_idx > 0:
            lines.append(r"\addlinespace[2pt]")
        for s_idx, st in enumerate(STRATA):
            lb = c_p.loc[(m_key, st, "linear", "base")]
            lrp = c_p.loc[(m_key, st, "linear", "rp")]
            mb = c_p.loc[(m_key, st, "mlp", "base")]
            mrp = c_p.loc[(m_key, st, "mlp", "rp")]
            m_ct = ct_p.loc[(m_key, st, "mlp", "RP_minus_Base")]

            n_p = int(lb["n_pairs"])
            k_r = int(lb["n_repos"])
            m_col = lim_map[m_key] if s_idx == 0 else ""

            if n_p == 0:
                lines.append(f"{m_col} & {st_lab[st]} & 0 (0/0) & 0 & --- & --- & --- & --- & --- \\\\")
                continue

            p_col = f"{n_p} ({int(lb['n_shorter'])}/{int(lb['n_longer'])})"
            k_col = f"{k_r}$^\\dagger$" if k_r < MIN_REPOS_CI else str(k_r)
            sloc_col = f"{int(lb['sloc_min'])}--{int(lb['sloc_max'])}"
            lin_w = f"{float(lb['win_rate_repo_eq']):.3f} / {float(lrp['win_rate_repo_eq']):.3f}"
            mlp_w = f"{float(mb['win_rate_repo_eq']):.3f} / {float(mrp['win_rate_repo_eq']):.3f}"
            mlp_d = fmt_ci_pp(float(m_ct["diff_win_rate"]), float(m_ct["ci_lo"]), float(m_ct["ci_hi"]))
            if math.isnan(float(lb["signed_r"])):
                r_col = "---"
            else:
                r_col = f"{fmt_r(float(lb['signed_r']))} $\\to$ {fmt_r(float(lrp['signed_r']))}"
            lines.append(f"{m_col} & {st_lab[st]} & {p_col} & {k_col} & {sloc_col} & {lin_w} & {mlp_w} & {mlp_d} & {r_col} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textbf{Panel B. Shared-untruncated intersections on Pooled-24 (no backbone screening by performance)}} \\",
        r"\midrule",
        f"All 5 backbones & Shared & {int(sh5_sup['n_pairs'])} (0/0) & {int(sh5_sup['n_repos'])} & --- & --- & --- & --- & --- \\\\",
    ])

    sh4_p_col = f"{int(sh4_sup['n_pairs'])} ({int(sh4_sup['n_shorter'])}/{int(sh4_sup['n_longer'])})"
    sh4_k_col = str(int(sh4_sup["n_repos"]))
    sh4_sloc_col = f"{int(sh4_sup['sloc_min'])}--{int(sh4_sup['sloc_max'])}"
    for idx4, m_key in enumerate(NON_CODET5_MODELS):
        rl = sh4_res.loc[(m_key, "linear")]
        rm = sh4_res.loc[(m_key, "mlp")]
        lin_w = f"{float(rl['base_win_repo_eq']):.3f} / {float(rl['rp_win_repo_eq']):.3f}"
        mlp_w = f"{float(rm['base_win_repo_eq']):.3f} / {float(rm['rp_win_repo_eq']):.3f}"
        mlp_d = fmt_ci_pp(
            float(rm["RP_minus_Base_diff_pp"]) / 100.0,
            float(rm["RP_minus_Base_ci_lo_pp"]) / 100.0,
            float(rm["RP_minus_Base_ci_hi_pp"]) / 100.0,
        )
        r_col = f"{fmt_r(float(rl['base_signed_r']))} $\\to$ {fmt_r(float(rl['rp_signed_r']))}"
        lines.append(
            f"{lim_map[m_key]} & 4-shared & {sh4_p_col if idx4 == 0 else ''} & {sh4_k_col if idx4 == 0 else ''} & "
            f"{sh4_sloc_col if idx4 == 0 else ''} & {lin_w} & {mlp_w} & {mlp_d} & {r_col} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        (
            r"\item Strictly descriptive post-hoc stratification of already-inspected external pairs using cached single-prefix "
            r"token counts (truncated iff $\text{tokens}>\text{max\_length}$; zero boundary equalities; zero pair-score ties across all cells). "
            r"Sh/Lg gives shorter-/longer-fix pair counts; $\dagger$ marks $K<8$ supported repositories (descriptive point estimates only, no CI); "
            r"``---'' marks zero-sample cells or $n_{\text{files}}<3$ (insufficient for non-degenerate Pearson $r$). "
            r"Across all 26 Pooled-24 head--stratum combinations with $K\ge 8$ (52 $R{-}\text{Base}$ and $R{+}P{-}\text{Base}$ contrasts), "
            r"$R{-}\text{Base}$ equals $R{+}P{-}\text{Base}$ in 25/26 combinations (differing only on Qwen 3B MLP Both: $+2.95$ vs.\ $+3.64$~pp, both spanning zero), "
            r"all 13/13 Linear $K\ge 8$ CIs span zero, and only Qwen 1.5B MLP Neither ($+7.87$~pp, $[+1.12, +15.34]$; 4-shared $+7.21$~pp, $[+1.32, +14.41]$) "
            r"excludes zero unadjusted. MLP signed $r$ shifts negative under $R$ and $R{+}P$ in every non-empty stratum ($-.149$ to $-.652$ across the four non-CodeT5+ backbones). "
            r"Strata co-vary sharply with SLOC range, language mix (e.g., 4-shared is 38 Java / 12 Python), directional balance, difficulty, and repository mix; "
            r"differences cannot be attributed to truncation and do not constitute matched token budgets, independent validation, or full-context causal effects. "
            r"Complete Dev-21/H1/H2/Pooled four-pattern coverage, all four conditions (Base, $R$, $P$, $R{+}P$), and $R{-}\text{Base}$ ledgers are bundled in the replication package."
        ),
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table*}",
    ])

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    proto_path = ev / "trunc52_protocol.txt"
    meta_path = ev / "trunc52_meta.json"
    tpairs_path = ev / "trunc52_pairs.csv"
    a51_path = ev / "ablation51_pairs.csv"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert sha256_file(proto_path) == meta["protocol_sha256"], "trunc52_protocol.txt SHA-256 mismatch"
    assert sha256_file(tpairs_path) == meta["outputs"]["trunc52_pairs_csv_sha256"], "trunc52_pairs.csv SHA-256 mismatch"
    assert sha256_file(a51_path) == meta["bundled_input_hashes"]["ablation51_pairs.csv"], "ablation51_pairs.csv SHA-256 mismatch"

    tdf = pd.read_csv(tpairs_path)
    assert len(tdf) == 2200, len(tdf)
    assert set(tdf["cohort"]) == {"dev21", "H1", "H2"}
    assert set(tdf["model"]) == set(MODEL_KEYS)
    assert np.isfinite(tdf.select_dtypes("number")).all().all()

    # Re-verify strict > max_length truncation classification
    re_tb = (tdf["tokens_buggy"] > tdf["max_length"]).astype(int)
    re_tc = (tdf["tokens_clean"] > tdf["max_length"]).astype(int)
    assert (re_tb == tdf["trunc_buggy"]).all(), "trunc_buggy mismatch"
    assert (re_tc == tdf["trunc_clean"]).all(), "trunc_clean mismatch"
    assert int((tdf["tokens_buggy"] == tdf["max_length"]).sum() + (tdf["tokens_clean"] == tdf["max_length"]).sum()) == 0
    re_pat = np.where((re_tb == 0) & (re_tc == 0), "neither",
             np.where((re_tb == 1) & (re_tc == 0), "touched_only",
             np.where((re_tb == 0) & (re_tc == 1), "control_only", "both")))
    re_st = np.where(re_pat == "neither", "neither", np.where(re_pat == "both", "both", "single_side"))
    assert (re_pat == tdf["trunc_pattern"].to_numpy()).all(), "trunc_pattern mismatch"
    assert (re_st == tdf["trunc_stratum"].to_numpy()).all(), "trunc_stratum mismatch"

    # Load v51 common-rerun scores and verify alignment & wins
    a51 = pd.read_csv(a51_path, float_precision="round_trip")
    assert len(a51) == 2400, len(a51)
    for ck in CONDS:
        re_w = pair_win(a51[f"{ck}_sb"].to_numpy(dtype=np.float64), a51[f"{ck}_sc"].to_numpy(dtype=np.float64))
        assert np.array_equal(re_w, a51[f"{ck}_win"].to_numpy(dtype=np.float64)), ck

    tdf_ext = tdf[tdf["cohort"].isin(["H1", "H2"])].copy()
    assert len(tdf_ext) == 1200, len(tdf_ext)
    merged = a51.merge(
        tdf_ext[
            [
                "cohort",
                "pair_id",
                "repo",
                "language",
                "sloc_buggy",
                "sloc_clean",
                "buggy_is_shorter",
                "model",
                "max_length",
                "tokens_buggy",
                "tokens_clean",
                "trunc_buggy",
                "trunc_clean",
                "trunc_pattern",
                "trunc_stratum",
            ]
        ],
        on=["cohort", "pair_id", "repo", "language", "sloc_buggy", "sloc_clean", "buggy_is_shorter", "model"],
        how="inner",
        validate="many_to_one",
    )
    assert len(merged) == 2400, f"Merge alignment failed: {len(merged)}"

    # 1. Coverage table (Dev-21, H1, H2, Pooled)
    scope_tdf = {
        "dev21": tdf[tdf["cohort"] == "dev21"],
        "H1": tdf[tdf["cohort"] == "H1"],
        "H2": tdf[tdf["cohort"] == "H2"],
        "Pooled": tdf_ext,
    }
    cov_rows: list[dict[str, object]] = []
    for sc in ALL_SCOPES:
        sub_sc = scope_tdf[sc]
        for m_key in MODEL_KEYS:
            gm = sub_sc[sub_sc["model"] == m_key]
            n_tot = len(gm)
            n_rep_tot = int(gm["repo"].nunique())
            max_len = int(gm["max_length"].iloc[0])
            n_files_tot = 2 * n_tot
            n_b_tr = int(gm["trunc_buggy"].sum())
            n_c_tr = int(gm["trunc_clean"].sum())
            n_f_tr = n_b_tr + n_c_tr
            n_f_eq = int((gm["tokens_buggy"] == max_len).sum() + (gm["tokens_clean"] == max_len).sum())

            for pat in PATTERNS:
                if pat == "single_side":
                    gp = gm[gm["trunc_stratum"] == "single_side"]
                else:
                    gp = gm[gm["trunc_pattern"] == pat]
                np_cnt = len(gp)
                nr_cnt = int(gp["repo"].nunique()) if np_cnt > 0 else 0
                n_sh = int(gp["buggy_is_shorter"].sum()) if np_cnt > 0 else 0
                n_lg = np_cnt - n_sh
                n_jv = int((gp["language"] == "java").sum()) if np_cnt > 0 else 0
                n_py = int((gp["language"] == "python").sum()) if np_cnt > 0 else 0
                smin, smed, smax = sloc_stats(gp)
                cov_rows.append(
                    {
                        "scope": sc,
                        "model": m_key,
                        "max_length": max_len,
                        "n_pairs_total": n_tot,
                        "n_repos_total": n_rep_tot,
                        "n_files_total": n_files_tot,
                        "n_files_trunc": n_f_tr,
                        "pct_files_trunc": 100.0 * n_f_tr / n_files_tot,
                        "n_files_eq_max": n_f_eq,
                        "n_buggy_trunc": n_b_tr,
                        "n_clean_trunc": n_c_tr,
                        "pattern": pat,
                        "n_pairs": np_cnt,
                        "pct_pairs": 100.0 * np_cnt / n_tot,
                        "n_repos": nr_cnt,
                        "n_shorter": n_sh,
                        "n_longer": n_lg,
                        "pct_shorter": (100.0 * n_sh / np_cnt) if np_cnt > 0 else math.nan,
                        "n_java": n_jv,
                        "n_python": n_py,
                        "sloc_min": smin,
                        "sloc_median": smed,
                        "sloc_max": smax,
                    }
                )
    cov_df = pd.DataFrame(cov_rows)
    assert len(cov_df) == 100, len(cov_df)

    # 2 & 3. Primary 3-stratum cells and contrasts on external scopes
    scope_merged = {
        "Pooled": merged,
        "H2": merged[merged["cohort"] == "H2"],
        "H1": merged[merged["cohort"] == "H1"],
    }
    cell_rows: list[dict[str, object]] = []
    contrast_rows: list[dict[str, object]] = []

    for sc in EXT_SCOPES:
        sub_sc = scope_merged[sc]
        for m_key in MODEL_KEYS:
            for st in STRATA:
                g_ref = sub_sc[(sub_sc["model"] == m_key) & (sub_sc["trunc_stratum"] == st) & (sub_sc["head"] == "linear")]
                repos_sorted = sorted(g_ref["repo"].unique().tolist())
                n_repos = len(repos_sorted)
                n_pairs = len(g_ref)
                draw_idx = np.random.default_rng(SEED).integers(n_repos, size=(REPS, n_repos)) if n_repos >= MIN_REPOS_CI else None
                st_flag = sample_status_flag(n_pairs, n_repos)

                for h_key, _ in HEADS:
                    g = sub_sc[(sub_sc["model"] == m_key) & (sub_sc["trunc_stratum"] == st) & (sub_sc["head"] == h_key)].copy()
                    assert len(g) == n_pairs
                    assert sorted(g["repo"].unique().tolist()) == repos_sorted
                    n_files = 2 * n_pairs
                    n_sh = int(g["buggy_is_shorter"].sum()) if n_pairs > 0 else 0
                    n_lg = n_pairs - n_sh
                    n_jv = int((g["language"] == "java").sum()) if n_pairs > 0 else 0
                    n_py = int((g["language"] == "python").sum()) if n_pairs > 0 else 0
                    smin, smed, smax = sloc_stats(g)

                    log_sloc = (
                        np.log(np.concatenate([g["sloc_buggy"].to_numpy(dtype=np.float64), g["sloc_clean"].to_numpy(dtype=np.float64)]))
                        if n_pairs > 0
                        else np.array([], dtype=np.float64)
                    )

                    win_vecs: dict[str, np.ndarray] = {}
                    ties_exact_map: dict[str, int] = {}
                    r_map: dict[str, float] = {}
                    r_stat_map: dict[str, str] = {}

                    for ck in CONDS:
                        if n_pairs == 0:
                            cell_rows.append(
                                {
                                    "scope": sc,
                                    "model": m_key,
                                    "stratum": st,
                                    "head": h_key,
                                    "condition": ck,
                                    "n_pairs": 0,
                                    "n_files": 0,
                                    "n_repos": 0,
                                    "n_shorter": 0,
                                    "n_longer": 0,
                                    "pct_shorter": math.nan,
                                    "n_java": 0,
                                    "n_python": 0,
                                    "sloc_min": math.nan,
                                    "sloc_median": math.nan,
                                    "sloc_max": math.nan,
                                    "n_ties_exact": 0,
                                    "n_ties_1e12": 0,
                                    "win_rate_repo_eq": math.nan,
                                    "win_rate_pair": math.nan,
                                    "signed_r": math.nan,
                                    "r2": math.nan,
                                    "sample_status": st_flag,
                                    "r_status": "not_computed_zero_sample",
                                }
                            )
                            r_map[ck] = math.nan
                            r_stat_map[ck] = "not_computed_zero_sample"
                            ties_exact_map[ck] = 0
                            continue

                        sb = g[f"{ck}_sb"].to_numpy(dtype=np.float64)
                        sc_arr = g[f"{ck}_sc"].to_numpy(dtype=np.float64)
                        w = g[f"{ck}_win"].to_numpy(dtype=np.float64)
                        win_vecs[ck] = w
                        te = int(np.sum(sb == sc_arr))
                        t12 = int(np.sum(np.abs(sb - sc_arr) <= 1e-12))
                        ties_exact_map[ck] = te

                        rv = repo_means(g, w, repos_sorted)
                        wr_eq = float(np.mean(rv))
                        wr_pair = float(np.mean(w))
                        r_val, r2_val, r_stat = safe_pearson(log_sloc, np.concatenate([sb, sc_arr]))
                        r_map[ck] = r_val
                        r_stat_map[ck] = r_stat

                        cell_rows.append(
                            {
                                "scope": sc,
                                "model": m_key,
                                "stratum": st,
                                "head": h_key,
                                "condition": ck,
                                "n_pairs": n_pairs,
                                "n_files": n_files,
                                "n_repos": n_repos,
                                "n_shorter": n_sh,
                                "n_longer": n_lg,
                                "pct_shorter": 100.0 * n_sh / n_pairs,
                                "n_java": n_jv,
                                "n_python": n_py,
                                "sloc_min": smin,
                                "sloc_median": smed,
                                "sloc_max": smax,
                                "n_ties_exact": te,
                                "n_ties_1e12": t12,
                                "win_rate_repo_eq": wr_eq,
                                "win_rate_pair": wr_pair,
                                "signed_r": r_val,
                                "r2": r2_val,
                                "sample_status": st_flag,
                                "r_status": r_stat,
                            }
                        )

                    for cname, comp_cond in (("R_minus_Base", "r_only"), ("RP_minus_Base", "rp")):
                        if n_pairs == 0:
                            contrast_rows.append(
                                {
                                    "scope": sc,
                                    "model": m_key,
                                    "stratum": st,
                                    "head": h_key,
                                    "contrast": cname,
                                    "n_pairs": 0,
                                    "n_repos": 0,
                                    "n_shorter": 0,
                                    "n_longer": 0,
                                    "n_ties_base": 0,
                                    "n_ties_comp": 0,
                                    "diff_win_rate": math.nan,
                                    "ci_lo": math.nan,
                                    "ci_hi": math.nan,
                                    "diff_pp": math.nan,
                                    "ci_lo_pp": math.nan,
                                    "ci_hi_pp": math.nan,
                                    "ci_spans_zero": math.nan,
                                    "n_pair_pos": 0,
                                    "n_pair_neg": 0,
                                    "delta_signed_r": math.nan,
                                    "sample_status": st_flag,
                                    "ci_status": "not_computed_zero_sample",
                                    "r_status": "not_computed_zero_sample",
                                }
                            )
                            continue

                        d_vec = win_vecs[comp_cond] - win_vecs["base"]
                        rv_d = repo_means(g, d_vec, repos_sorted)
                        est_d, lo_d, hi_d, ci_st = bootstrap_ci_if_eligible(rv_d, draw_idx, n_pairs, n_repos)
                        dr = (
                            r_map[comp_cond] - r_map["base"]
                            if (not math.isnan(r_map[comp_cond]) and not math.isnan(r_map["base"]))
                            else math.nan
                        )
                        r_st_ct = r_stat_map[comp_cond] if r_stat_map[comp_cond] == r_stat_map["base"] else f"{r_stat_map['base']}|{r_stat_map[comp_cond]}"
                        contrast_rows.append(
                            {
                                "scope": sc,
                                "model": m_key,
                                "stratum": st,
                                "head": h_key,
                                "contrast": cname,
                                "n_pairs": n_pairs,
                                "n_repos": n_repos,
                                "n_shorter": n_sh,
                                "n_longer": n_lg,
                                "n_ties_base": ties_exact_map["base"],
                                "n_ties_comp": ties_exact_map[comp_cond],
                                "diff_win_rate": est_d,
                                "ci_lo": lo_d,
                                "ci_hi": hi_d,
                                "diff_pp": 100.0 * est_d,
                                "ci_lo_pp": 100.0 * lo_d if not math.isnan(lo_d) else math.nan,
                                "ci_hi_pp": 100.0 * hi_d if not math.isnan(hi_d) else math.nan,
                                "ci_spans_zero": float(int(lo_d <= 0.0 <= hi_d)) if not math.isnan(lo_d) else math.nan,
                                "n_pair_pos": int(np.sum(d_vec > 1e-12)),
                                "n_pair_neg": int(np.sum(d_vec < -1e-12)),
                                "delta_signed_r": dr,
                                "sample_status": st_flag,
                                "ci_status": ci_st,
                                "r_status": r_st_ct,
                            }
                        )

    cells_df = pd.DataFrame(cell_rows)
    contrasts_df = pd.DataFrame(contrast_rows)
    assert len(cells_df) == 360, len(cells_df)
    assert len(contrasts_df) == 180, len(contrasts_df)

    # 4 & 5. Shared-untruncated intersections (all 5 backbones; 4 non-CodeT5+ backbones)
    shared_specs = [
        ("all5_shared_untruncated", MODEL_KEYS),
        ("non_codet5_4_shared_untruncated", NON_CODET5_MODELS),
    ]
    shared_sup_rows: list[dict[str, object]] = []
    shared_res_rows: list[dict[str, object]] = []

    for sh_name, sh_models in shared_specs:
        piv = tdf[tdf["model"].isin(sh_models)].pivot(index=["cohort", "pair_id"], columns="model", values="trunc_stratum")
        untrunc_mask = (piv == "neither").all(axis=1)
        untrunc_pids = set(piv.index[untrunc_mask].get_level_values("pair_id"))

        # Support across all 4 scopes (using first model in set as pair-level metadata carrier)
        ref_model = sh_models[0]
        for sc in ALL_SCOPES:
            sub_ref = scope_tdf[sc]
            gm = sub_ref[sub_ref["model"] == ref_model]
            gs = gm[gm["pair_id"].isin(untrunc_pids)]
            n_tot = len(gm)
            np_cnt = len(gs)
            nr_cnt = int(gs["repo"].nunique()) if np_cnt > 0 else 0
            n_sh = int(gs["buggy_is_shorter"].sum()) if np_cnt > 0 else 0
            n_lg = np_cnt - n_sh
            n_jv = int((gs["language"] == "java").sum()) if np_cnt > 0 else 0
            n_py = int((gs["language"] == "python").sum()) if np_cnt > 0 else 0
            smin, smed, smax = sloc_stats(gs)
            shared_sup_rows.append(
                {
                    "shared_set": sh_name,
                    "scope": sc,
                    "n_pairs_total": n_tot,
                    "n_pairs": np_cnt,
                    "pct_pairs": 100.0 * np_cnt / n_tot,
                    "n_repos": nr_cnt,
                    "n_shorter": n_sh,
                    "n_longer": n_lg,
                    "pct_shorter": (100.0 * n_sh / np_cnt) if np_cnt > 0 else math.nan,
                    "n_java": n_jv,
                    "n_python": n_py,
                    "sloc_min": smin,
                    "sloc_median": smed,
                    "sloc_max": smax,
                    "sample_status": sample_status_flag(np_cnt, nr_cnt),
                }
            )

        # External performance on shared-untruncated pairs
        for sc in EXT_SCOPES:
            sub_sc = scope_merged[sc]
            sub_sh = sub_sc[sub_sc["pair_id"].isin(untrunc_pids)]
            g0 = sub_sh[(sub_sh["model"] == ref_model) & (sub_sh["head"] == "linear")]
            repos_sorted = sorted(g0["repo"].unique().tolist())
            n_pairs = len(g0)
            n_repos = len(repos_sorted)
            draw_idx = np.random.default_rng(SEED).integers(n_repos, size=(REPS, n_repos)) if n_repos >= MIN_REPOS_CI else None
            st_flag = sample_status_flag(n_pairs, n_repos)
            n_sh = int(g0["buggy_is_shorter"].sum()) if n_pairs > 0 else 0
            n_lg = n_pairs - n_sh
            n_jv = int((g0["language"] == "java").sum()) if n_pairs > 0 else 0
            n_py = int((g0["language"] == "python").sum()) if n_pairs > 0 else 0
            smin, smed, smax = sloc_stats(g0)

            for m_key in sh_models:
                for h_key, _ in HEADS:
                    g = sub_sh[(sub_sh["model"] == m_key) & (sub_sh["head"] == h_key)].copy()
                    assert len(g) == n_pairs
                    rec: dict[str, object] = {
                        "shared_set": sh_name,
                        "scope": sc,
                        "model": m_key,
                        "head": h_key,
                        "n_pairs": n_pairs,
                        "n_files": 2 * n_pairs,
                        "n_repos": n_repos,
                        "n_shorter": n_sh,
                        "n_longer": n_lg,
                        "n_java": n_jv,
                        "n_python": n_py,
                        "sloc_min": smin,
                        "sloc_median": smed,
                        "sloc_max": smax,
                        "sample_status": st_flag,
                    }
                    if n_pairs == 0:
                        for ck in CONDS:
                            rec[f"{ck}_win_repo_eq"] = math.nan
                            rec[f"{ck}_win_pair"] = math.nan
                            rec[f"{ck}_signed_r"] = math.nan
                            rec[f"{ck}_ties_exact"] = 0
                        for tag in ("R_minus_Base", "RP_minus_Base"):
                            rec[f"{tag}_diff_pp"] = math.nan
                            rec[f"{tag}_ci_lo_pp"] = math.nan
                            rec[f"{tag}_ci_hi_pp"] = math.nan
                            rec[f"{tag}_ci_spans_zero"] = math.nan
                        rec["ci_status"] = "not_computed_zero_sample"
                        rec["r_status"] = "not_computed_zero_sample"
                    else:
                        log_sloc = np.log(
                            np.concatenate([g["sloc_buggy"].to_numpy(dtype=np.float64), g["sloc_clean"].to_numpy(dtype=np.float64)])
                        )
                        w_map: dict[str, np.ndarray] = {}
                        r_st_last = "ok"
                        for ck in CONDS:
                            sb = g[f"{ck}_sb"].to_numpy(dtype=np.float64)
                            sc_arr = g[f"{ck}_sc"].to_numpy(dtype=np.float64)
                            w = g[f"{ck}_win"].to_numpy(dtype=np.float64)
                            w_map[ck] = w
                            rv = repo_means(g, w, repos_sorted)
                            r_val, _, r_st = safe_pearson(log_sloc, np.concatenate([sb, sc_arr]))
                            r_st_last = r_st
                            rec[f"{ck}_win_repo_eq"] = float(np.mean(rv))
                            rec[f"{ck}_win_pair"] = float(np.mean(w))
                            rec[f"{ck}_signed_r"] = r_val
                            rec[f"{ck}_ties_exact"] = int(np.sum(sb == sc_arr))
                        ci_st_last = ""
                        for tag, comp_ck in (("R_minus_Base", "r_only"), ("RP_minus_Base", "rp")):
                            rv_d = repo_means(g, w_map[comp_ck] - w_map["base"], repos_sorted)
                            est_d, lo_d, hi_d, ci_st = bootstrap_ci_if_eligible(rv_d, draw_idx, n_pairs, n_repos)
                            ci_st_last = ci_st
                            rec[f"{tag}_diff_pp"] = 100.0 * est_d
                            rec[f"{tag}_ci_lo_pp"] = 100.0 * lo_d if not math.isnan(lo_d) else math.nan
                            rec[f"{tag}_ci_hi_pp"] = 100.0 * hi_d if not math.isnan(hi_d) else math.nan
                            rec[f"{tag}_ci_spans_zero"] = float(int(lo_d <= 0.0 <= hi_d)) if not math.isnan(lo_d) else math.nan
                        rec["ci_status"] = ci_st_last
                        rec["r_status"] = r_st_last
                    shared_res_rows.append(rec)

    shared_sup_df = pd.DataFrame(shared_sup_rows)
    shared_res_df = pd.DataFrame(shared_res_rows)
    assert len(shared_sup_df) == 8, len(shared_sup_df)
    assert len(shared_res_df) == 54, len(shared_res_df)

    cov_df.to_csv(ev / "trunc52_coverage.csv", index=False)
    cells_df.to_csv(ev / "trunc52_strata_cells.csv", index=False)
    contrasts_df.to_csv(ev / "trunc52_strata_contrasts.csv", index=False)
    shared_sup_df.to_csv(ev / "trunc52_shared_support.csv", index=False)
    shared_res_df.to_csv(ev / "trunc52_shared_results.csv", index=False)

    build_table_tex(cov_df, cells_df, contrasts_df, shared_sup_df, shared_res_df, ev.parent / "generated" / "trunc52.tex")
    print(
        f"Rebuilt trunc52_coverage.csv ({len(cov_df)}), trunc52_strata_cells.csv ({len(cells_df)}), "
        f"trunc52_strata_contrasts.csv ({len(contrasts_df)}), trunc52_shared_support.csv ({len(shared_sup_df)}), "
        f"trunc52_shared_results.csv ({len(shared_res_df)}), and ../generated/trunc52.tex."
    )


if __name__ == "__main__":
    main()
