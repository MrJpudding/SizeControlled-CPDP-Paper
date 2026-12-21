"""Strictly offline evaluation and verification for v47 general-activity placebo diagnostic.

Reads ONLY bundled sanitized tables (placebo47_git_manifest.csv,
placebo47_funnel.csv, placebo47_groups.csv) with ZERO Git access, ZERO network
access, and ZERO scikit-learn imports. Verifies all protocol invariants,
funnel arithmetic, caliper bounds, directional balance, and pure-Python parity,
then rebuilds:
  - placebo47_repos.csv
  - placebo47_summary.csv
  - ../generated/placebo47.tex

Run from source/evidence/:
    python -X utf8 -B placebo47.py
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
REPS = 50000
COMMIT_TS_MIN = int(datetime(2024, 6, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
COMMIT_TS_MAX = int(datetime(2026, 5, 29, 23, 59, 59, tzinfo=timezone.utc).timestamp())
MIN_SLOC = 30
MAX_FILE_BYTES = 250_000
MIN_DIFF_LINES = 1
MAX_DIFF_LINES = 80
MAX_GROUPS_PER_DIR = 5

REGIMES = [
    ("main", "Primary (no future screen)"),
    ("followup180_both_arms", "180d no-kw ctrl (both arms)"),
    ("unflagged_both_arms", "Unflagged boundary (both arms)"),
    ("active_both_arms", "Both sides >0 (both arms)"),
    ("partner_active_both_arms", "Ctrl >0 (both arms)"),
]

SCOPES = ["Pooled", "H2", "H1"]


def pair_wins(c_t: np.ndarray, c_c: np.ndarray) -> np.ndarray:
    return 0.5 + 0.5 * np.sign(np.asarray(c_t, dtype=np.float64) - np.asarray(c_c, dtype=np.float64))


def boot_repo_cluster(
    df: pd.DataFrame,
    seed: int = SEED,
    reps: int = REPS,
) -> dict[str, float | int]:
    """Compute equal-repo and group-weighted means with shared repo-cluster bootstrap CIs."""
    repos = sorted(df["repo"].unique().tolist())
    k = len(repos)
    if k == 0:
        return {
            "n_repos": 0,
            "n_groups": 0,
            "n_short": 0,
            "n_long": 0,
            "eq_repo_kw_acc": np.nan,
            "eq_repo_kw_ci_lo": np.nan,
            "eq_repo_kw_ci_hi": np.nan,
            "eq_repo_nonkw_acc": np.nan,
            "eq_repo_nonkw_ci_lo": np.nan,
            "eq_repo_nonkw_ci_hi": np.nan,
            "eq_repo_diff": np.nan,
            "eq_repo_diff_ci_lo": np.nan,
            "eq_repo_diff_ci_hi": np.nan,
            "grp_w_kw_acc": np.nan,
            "grp_w_kw_ci_lo": np.nan,
            "grp_w_kw_ci_hi": np.nan,
            "grp_w_nonkw_acc": np.nan,
            "grp_w_nonkw_ci_lo": np.nan,
            "grp_w_nonkw_ci_hi": np.nan,
            "grp_w_diff": np.nan,
            "grp_w_diff_ci_lo": np.nan,
            "grp_w_diff_ci_hi": np.nan,
            "kw_ties": 0,
            "kw_tie_rate": np.nan,
            "nonkw_ties": 0,
            "nonkw_tie_rate": np.nan,
            "repo_pos": 0,
            "repo_tie": 0,
            "repo_neg": 0,
        }

    grp = df.groupby("repo", sort=True)
    n_vec = grp.size().reindex(repos).to_numpy(dtype=np.float64)
    kw_sum = grp["win_kw"].sum().reindex(repos).to_numpy(dtype=np.float64)
    nk_sum = grp["win_nonkw"].sum().reindex(repos).to_numpy(dtype=np.float64)
    df_sum = grp["diff_kw_minus_nonkw"].sum().reindex(repos).to_numpy(dtype=np.float64)

    kw_rm = kw_sum / n_vec
    nk_rm = nk_sum / n_vec
    df_rm = df_sum / n_vec

    # Shared draw indices across arms and contrasts (seed=42, 50,000 reps)
    rng = np.random.default_rng(seed)
    idx = rng.integers(k, size=(reps, k))

    def q95(samples: np.ndarray) -> tuple[float, float]:
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return float(lo), float(hi)

    eq_kw_lo, eq_kw_hi = q95(kw_rm[idx].mean(axis=1))
    eq_nk_lo, eq_nk_hi = q95(nk_rm[idx].mean(axis=1))
    eq_df_lo, eq_df_hi = q95(df_rm[idx].mean(axis=1))

    denom_b = n_vec[idx].sum(axis=1)
    gw_kw_lo, gw_kw_hi = q95(kw_sum[idx].sum(axis=1) / denom_b)
    gw_nk_lo, gw_nk_hi = q95(nk_sum[idx].sum(axis=1) / denom_b)
    gw_df_lo, gw_df_hi = q95(df_sum[idx].sum(axis=1) / denom_b)

    n_tot = int(len(df))
    kw_ties = int(df["tie_kw"].sum())
    nk_ties = int(df["tie_nonkw"].sum())

    return {
        "n_repos": k,
        "n_groups": n_tot,
        "n_short": int((df["direction"] == "short").sum()),
        "n_long": int((df["direction"] == "long").sum()),
        "eq_repo_kw_acc": float(kw_rm.mean()),
        "eq_repo_kw_ci_lo": eq_kw_lo,
        "eq_repo_kw_ci_hi": eq_kw_hi,
        "eq_repo_nonkw_acc": float(nk_rm.mean()),
        "eq_repo_nonkw_ci_lo": eq_nk_lo,
        "eq_repo_nonkw_ci_hi": eq_nk_hi,
        "eq_repo_diff": float(df_rm.mean()),
        "eq_repo_diff_ci_lo": eq_df_lo,
        "eq_repo_diff_ci_hi": eq_df_hi,
        "grp_w_kw_acc": float(kw_sum.sum() / n_vec.sum()),
        "grp_w_kw_ci_lo": gw_kw_lo,
        "grp_w_kw_ci_hi": gw_kw_hi,
        "grp_w_nonkw_acc": float(nk_sum.sum() / n_vec.sum()),
        "grp_w_nonkw_ci_lo": gw_nk_lo,
        "grp_w_nonkw_ci_hi": gw_nk_hi,
        "grp_w_diff": float(df_sum.sum() / n_vec.sum()),
        "grp_w_diff_ci_lo": gw_df_lo,
        "grp_w_diff_ci_hi": gw_df_hi,
        "kw_ties": kw_ties,
        "kw_tie_rate": float(kw_ties / n_tot),
        "nonkw_ties": nk_ties,
        "nonkw_tie_rate": float(nk_ties / n_tot),
        "repo_pos": int((df_rm > 1e-12).sum()),
        "repo_tie": int((np.abs(df_rm) <= 1e-12).sum()),
        "repo_neg": int((df_rm < -1e-12).sum()),
    }


def verify_inputs_and_invariants(
    manifest: pd.DataFrame, funnel: pd.DataFrame, groups: pd.DataFrame
) -> None:
    assert len(manifest) == 24, f"Expected 24 repos, got {len(manifest)}"
    assert len(funnel) == 48, f"Expected 48 funnel rows, got {len(funnel)}"
    assert manifest["repo"].is_unique
    assert set(manifest["cohort"]) == {"H1", "H2"}
    assert int((manifest["cohort"] == "H2").sum()) == 16
    assert int((manifest["cohort"] == "H1").sum()) == 8
    assert set(funnel["repo"]) == set(manifest["repo"])
    assert set(funnel["arm"]) == {"kw", "nonkw"}
    assert groups["group_id"].is_unique

    # Verify funnel arithmetic
    for r in funnel.itertuples(index=False):
        assert int(r.arm_eval_candidates) == min(200, int(r.arm_single_prod_m))
        assert int(r.arm_truncated_cap200) == max(0, int(r.arm_single_prod_m) - 200)
        excl_sum = (
            int(r.excl_diff_non_numeric)
            + int(r.excl_diff_lines_range)
            + int(r.excl_touched_blob_missing_or_size)
            + int(r.excl_touched_sloc_lt30)
            + int(r.excl_no_ctrl_tree)
            + int(r.excl_no_caliper_ctrl_180)
        )
        assert excl_sum + int(r.surviving_pairs_total) == int(r.arm_eval_candidates), r.repo
        assert int(r.surviving_pairs_short) + int(r.surviving_pairs_long) == int(r.surviving_pairs_total)
        assert int(r.final_groups_per_dir) == min(
            MAX_GROUPS_PER_DIR,
            int(r.matched_groups_before_cap_short),
            int(r.matched_groups_before_cap_long),
        )
        assert int(r.final_groups_total) == 2 * int(r.final_groups_per_dir)
        assert int(r.support_loss_vs_10) == 10 - int(r.final_groups_total)
        assert int(r.reused_touched_pairs) == int(r.final_groups_total) - int(r.unique_touched_paths)
        assert int(r.reused_ctrl_pairs) == int(r.final_groups_total) - int(r.unique_ctrl_paths)

    # Verify group invariants against protocol and manifest
    g_cnt = groups.groupby("repo").size().to_dict()
    for r in manifest.itertuples(index=False):
        assert g_cnt.get(r.repo, 0) == int(r.final_groups_total), r.repo

    for repo, sub in groups.groupby("repo"):
        n_s = int((sub["direction"] == "short").sum())
        n_l = int((sub["direction"] == "long").sum())
        assert n_s == n_l <= MAX_GROUPS_PER_DIR, (repo, n_s, n_l)

    for arm in ("kw", "nonkw"):
        ts = groups[f"{arm}_commit_ts"]
        assert ((ts >= COMMIT_TS_MIN) & (ts <= COMMIT_TS_MAX)).all()
        dl = groups[f"{arm}_diff_lines"]
        assert ((dl >= MIN_DIFF_LINES) & (dl <= MAX_DIFF_LINES)).all()
        bt = groups[f"{arm}_bytes_t"]
        bc = groups[f"{arm}_bytes_c"]
        assert ((bt > 0) & (bt <= MAX_FILE_BYTES)).all()
        assert ((bc > 0) & (bc <= MAX_FILE_BYTES)).all()
        st = groups[f"{arm}_sloc_t"].astype(int)
        sc = groups[f"{arm}_sloc_c"].astype(int)
        assert (st >= MIN_SLOC).all() and (sc >= MIN_SLOC).all()
        assert (st != sc).all()
        lo = np.minimum(st, sc)
        hi = np.maximum(st, sc)
        assert (10 * hi <= 11 * lo).all(), f"Caliper violated in {arm}"
        exp_dir = np.where(st < sc, "short", "long")
        assert (exp_dir == groups["direction"].to_numpy()).all(), f"Direction mismatch in {arm}"
        ok_mask = groups[f"{arm}_hist_ok"] == 1
        assert int(groups.loc[ok_mask, f"{arm}_c_t"].isna().sum()) == 0
        assert int(groups.loc[ok_mask, f"{arm}_c_c"].isna().sum()) == 0
        cw_exp = (
            (groups.loc[ok_mask, f"{arm}_shallow_inside"] > 0)
            | (groups.loc[ok_mask, f"{arm}_older"] == 0)
        ).astype(int)
        assert (cw_exp == groups.loc[ok_mask, f"{arm}_coverage_warning"].astype(int)).all()
        c180_exp = (
            (groups[f"{arm}_obs_180d"] == 1) & (groups[f"{arm}_ctrl_future_kw_180d"] == 0)
        ).astype(int)
        assert (c180_exp == groups[f"{arm}_clean_180d"].astype(int)).all()


def verify_pure_python(groups: pd.DataFrame, sum_df: pd.DataFrame, repos_df: pd.DataFrame) -> None:
    """Independent pure-Python cross-check of all per-repo and summary means."""
    recs = groups.to_dict(orient="records")

    def keep_regime(r: dict[str, object], regime: str) -> bool:
        if not (int(r["kw_hist_ok"]) == 1 and int(r["nonkw_hist_ok"]) == 1):
            return False
        if regime == "main":
            return True
        if regime == "followup180_both_arms":
            return int(r["kw_clean_180d"]) == 1 and int(r["nonkw_clean_180d"]) == 1
        if regime == "unflagged_both_arms":
            return int(r["kw_coverage_warning"]) == 0 and int(r["nonkw_coverage_warning"]) == 0
        if regime == "active_both_arms":
            return (
                int(r["kw_c_t"]) > 0
                and int(r["kw_c_c"]) > 0
                and int(r["nonkw_c_t"]) > 0
                and int(r["nonkw_c_c"]) > 0
            )
        if regime == "partner_active_both_arms":
            return int(r["kw_c_c"]) > 0 and int(r["nonkw_c_c"]) > 0
        raise ValueError(regime)

    def py_win(ct: int, cc: int) -> float:
        return 1.0 if ct > cc else (0.5 if ct == cc else 0.0)

    # Check per-repo table
    by_repo_main: dict[str, list[dict[str, object]]] = {}
    for r in recs:
        if keep_regime(r, "main"):
            by_repo_main.setdefault(str(r["repo"]), []).append(r)
    for row in repos_df.itertuples(index=False):
        sub = by_repo_main.get(str(row.repo), [])
        assert len(sub) == int(row.n_groups)
        kw_m = sum(py_win(int(x["kw_c_t"]), int(x["kw_c_c"])) for x in sub) / len(sub)
        nk_m = sum(py_win(int(x["nonkw_c_t"]), int(x["nonkw_c_c"])) for x in sub) / len(sub)
        assert abs(kw_m - float(row.kw_acc)) < 1e-14
        assert abs(nk_m - float(row.nonkw_acc)) < 1e-14
        assert abs((kw_m - nk_m) - float(row.diff_kw_minus_nonkw)) < 1e-14

    # Check summary table
    for row in sum_df.itertuples(index=False):
        sub = [
            r
            for r in recs
            if keep_regime(r, str(row.regime))
            and (row.scope == "Pooled" or str(r["cohort"]) == str(row.scope))
        ]
        assert len(sub) == int(row.n_groups)
        if not sub:
            continue
        by_r: dict[str, list[tuple[float, float]]] = {}
        for r in sub:
            wk = py_win(int(r["kw_c_t"]), int(r["kw_c_c"]))
            wn = py_win(int(r["nonkw_c_t"]), int(r["nonkw_c_c"]))
            by_r.setdefault(str(r["repo"]), []).append((wk, wn))
        assert len(by_r) == int(row.n_repos)
        eq_kw = sum(sum(x[0] for x in v) / len(v) for v in by_r.values()) / len(by_r)
        eq_nk = sum(sum(x[1] for x in v) / len(v) for v in by_r.values()) / len(by_r)
        gw_kw = sum(x[0] for v in by_r.values() for x in v) / len(sub)
        gw_nk = sum(x[1] for v in by_r.values() for x in v) / len(sub)
        assert abs(eq_kw - float(row.eq_repo_kw_acc)) < 1e-14
        assert abs(eq_nk - float(row.eq_repo_nonkw_acc)) < 1e-14
        assert abs((eq_kw - eq_nk) - float(row.eq_repo_diff)) < 1e-14
        assert abs(gw_kw - float(row.grp_w_kw_acc)) < 1e-14
        assert abs(gw_nk - float(row.grp_w_nonkw_acc)) < 1e-14
        assert abs((gw_kw - gw_nk) - float(row.grp_w_diff)) < 1e-14


def fmt_pp_ci(delta: float, lo: float, hi: float) -> str:
    return f"{100.0 * delta:+.2f} [{100.0 * lo:+.2f}, {100.0 * hi:+.2f}]"


def fmt_pp_ci_tex(delta: float, lo: float, hi: float) -> str:
    def f1(v: float) -> str:
        s = f"{100.0 * v:+.2f}"
        return f"${s}$"

    return f"{f1(delta)} [{f1(lo)}, {f1(hi)}]"


def build_tex_table(sum_df: pd.DataFrame, out_path: Path) -> None:
    """Emit compact publication-ready LaTeX table generated/placebo47.tex."""
    by_key = {(r.regime, r.scope): r for r in sum_df.itertuples(index=False)}

    def row_line(label: str, r: object) -> str:
        cov = f"{int(r.n_repos)} / {int(r.n_groups)} ({int(r.n_short)}/{int(r.n_long)})"
        kw_s = f"{r.eq_repo_kw_acc:.4f} ({int(r.kw_ties)})"
        nk_s = f"{r.eq_repo_nonkw_acc:.4f} ({int(r.nonkw_ties)})"
        df_s = fmt_pp_ci_tex(r.eq_repo_diff, r.eq_repo_diff_ci_lo, r.eq_repo_diff_ci_hi)
        gw_s = f"${100.0 * r.grp_w_diff:+.2f}$"
        wlt = f"{int(r.repo_pos)}/{int(r.repo_tie)}/{int(r.repo_neg)}"
        return f"{label} & {cov} & {kw_s} & {nk_s} & {df_s} & {gw_s} & {wlt}\\\\"

    lines = [
        r"\begin{table*}[tp]\centering",
        r"\caption{Post-hoc symmetric general-activity placebo diagnostic across all 24 external repositories: parent-reachable 365-day literal-path non-merge commit counts on freshly sampled keyword-touch versus non-keyword-touch commits matched by repository, UTC quarter, and length direction.}",
        r"\label{t:placebo47}\footnotesize",
        r"\renewcommand{\arraystretch}{0.98}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"Regime / Cohort & Repos / Grps (S/L) & Keyword (ties) & Non-kw (ties) & Kw ${}-{}$ Non-kw eq.-repo (pp) [95\% CI] & Grp.-wt.\ (pp) & $+/0/-$\\\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel A. Primary symmetric sampling (no future screen on either arm; max 5 groups/direction/repo; 18-group H2 shortfall)}}\\\midrule",
        row_line("Pooled (all 24 repos)", by_key[("main", "Pooled")]),
        row_line("Holdout-2 (16 repos)", by_key[("main", "H2")]),
        row_line("Holdout-1 (8 repos; small $K$)", by_key[("main", "H1")]),
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel B. Symmetric paired sensitivities (groups retained only when both arms satisfy the criterion simultaneously; Pooled)}}\\\midrule",
        row_line("180d no-kw control (both arms)", by_key[("followup180_both_arms", "Pooled")]),
        row_line("Unflagged boundary (both arms)", by_key[("unflagged_both_arms", "Pooled")]),
        row_line("Both sides ${>}0$ (both arms)", by_key[("active_both_arms", "Pooled")]),
        row_line("Control ${>}0$ (both arms)", by_key[("partner_active_both_arms", "Pooled")]),
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Fixed post-hoc diagnostic on freshly sampled single-production-file commits in 2024-06-01--2026-05-29 UTC (first-parent non-merge, status \texttt{M}, 1--80 diff lines, parent $\ge 30$ SLOC and $\le 250{,}000$ bytes, non-equal-SLOC untouched control under smaller-denominator $\le 10\%$ caliper, blind seed-42 hash order capped at 200 candidates/arm and 180 controls/commit, zero commit reuse, equal short/long counts up to 5/direction/repo). "
        r"Neither arm certifies true defect presence or absence; scores are never differenced against or substituted for the locked 240-pair cohorts. "
        r"Predictor counts parent-reachable non-merge literal-path commits in $(T_p{-}365\mathrm{d},T_p]$ without rename following (half-credit ties; 0 missing lookups; future commits never enter prediction). "
        r"Equal-repository means and unadjusted repository-cluster bootstrap 95\% CIs (50,000 draws, seed 42); $+/0/-$ counts repositories with positive, tied, or negative paired differences; small-$K$ cohorts (such as Holdout-1, $K=8$) do not support strong inference. Zero-spanning intervals never imply equivalence, defect specificity, or prospective validation.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    manifest = pd.read_csv(ev / "placebo47_git_manifest.csv")
    funnel = pd.read_csv(ev / "placebo47_funnel.csv")
    groups = pd.read_csv(ev / "placebo47_groups.csv")

    verify_inputs_and_invariants(manifest, funnel, groups)

    # Score every valid group
    both_ok = (groups["kw_hist_ok"] == 1) & (groups["nonkw_hist_ok"] == 1)
    assert both_ok.all(), "Found missing history pairs; inspect hist_ok==0 handling"

    groups["win_kw"] = pair_wins(groups["kw_c_t"], groups["kw_c_c"])
    groups["win_nonkw"] = pair_wins(groups["nonkw_c_t"], groups["nonkw_c_c"])
    groups["tie_kw"] = (groups["kw_c_t"] == groups["kw_c_c"]).astype(int)
    groups["tie_nonkw"] = (groups["nonkw_c_t"] == groups["nonkw_c_c"]).astype(int)
    groups["diff_kw_minus_nonkw"] = groups["win_kw"] - groups["win_nonkw"]

    masks = {
        "main": both_ok,
        "followup180_both_arms": both_ok
        & (groups["kw_clean_180d"] == 1)
        & (groups["nonkw_clean_180d"] == 1),
        "unflagged_both_arms": both_ok
        & (groups["kw_coverage_warning"] == 0)
        & (groups["nonkw_coverage_warning"] == 0),
        "active_both_arms": both_ok
        & (groups["kw_c_t"] > 0)
        & (groups["kw_c_c"] > 0)
        & (groups["nonkw_c_t"] > 0)
        & (groups["nonkw_c_c"] > 0),
        "partner_active_both_arms": both_ok
        & (groups["kw_c_c"] > 0)
        & (groups["nonkw_c_c"] > 0),
    }

    # Build per-repo table
    funnel_idx = funnel.set_index(["repo", "arm"])
    repo_rows: list[dict[str, object]] = []
    for m in manifest.itertuples(index=False):
        sub = groups[groups["repo"] == m.repo]
        f_kw = funnel_idx.loc[(m.repo, "kw")]
        f_nk = funnel_idx.loc[(m.repo, "nonkw")]
        repo_rows.append(
            {
                "repo": m.repo,
                "cohort": m.cohort,
                "language": m.language,
                "n_groups": int(len(sub)),
                "n_short": int((sub["direction"] == "short").sum()),
                "n_long": int((sub["direction"] == "long").sum()),
                "support_loss_vs_10": int(10 - len(sub)),
                "kw_acc": float(sub["win_kw"].mean()),
                "kw_ties": int(sub["tie_kw"].sum()),
                "nonkw_acc": float(sub["win_nonkw"].mean()),
                "nonkw_ties": int(sub["tie_nonkw"].sum()),
                "diff_kw_minus_nonkw": float(sub["diff_kw_minus_nonkw"].mean()),
                "n_groups_followup180_both": int(masks["followup180_both_arms"][sub.index].sum()),
                "n_groups_unflagged_both": int(masks["unflagged_both_arms"][sub.index].sum()),
                "n_groups_active_both": int(masks["active_both_arms"][sub.index].sum()),
                "n_groups_partner_active_both": int(masks["partner_active_both_arms"][sub.index].sum()),
                "reused_touched_kw": int(f_kw["reused_touched_pairs"]),
                "reused_touched_nonkw": int(f_nk["reused_touched_pairs"]),
                "reused_ctrl_kw": int(f_kw["reused_ctrl_pairs"]),
                "reused_ctrl_nonkw": int(f_nk["reused_ctrl_pairs"]),
                "cross_arm_shared_touched_paths": int(f_kw["cross_arm_shared_touched_paths"]),
                "within_group_shared_any_path": int(f_kw["within_group_shared_any_path"]),
            }
        )
    repos_df = pd.DataFrame(repo_rows)

    # Build summary table across regimes x scopes
    sum_rows: list[dict[str, object]] = []
    for reg_key, reg_label in REGIMES:
        rmask = masks[reg_key]
        for scope in SCOPES:
            if scope == "Pooled":
                sub = groups[rmask]
            else:
                sub = groups[rmask & (groups["cohort"] == scope)]
            st = boot_repo_cluster(sub)
            small_note = (
                "small_repo_cluster_descriptive_only" if int(st["n_repos"]) < 12 else "unadjusted_cluster_ci"
            )
            sum_rows.append(
                {
                    "regime": reg_key,
                    "regime_label": reg_label,
                    "scope": scope,
                    **st,
                    "small_cluster_note": small_note,
                }
            )
    sum_df = pd.DataFrame(sum_rows)

    verify_pure_python(groups, sum_df, repos_df)

    repos_df.to_csv(ev / "placebo47_repos.csv", index=False)
    sum_df.to_csv(ev / "placebo47_summary.csv", index=False)
    build_tex_table(sum_df, ev.parent / "generated/placebo47.tex")

    print(
        f"Verified {len(groups)} matched groups across {len(repos_df)} repos "
        f"(H2={int((groups['cohort']=='H2').sum())}, H1={int((groups['cohort']=='H1').sum())}; "
        f"short={int((groups['direction']=='short').sum())}, long={int((groups['direction']=='long').sum())}; "
        f"missing=0)."
    )
    for r in sum_df.itertuples(index=False):
        print(
            f"  {r.regime:24s} | {r.scope:6s} | K={int(r.n_repos):2d} G={int(r.n_groups):3d} ({int(r.n_short):3d}s/{int(r.n_long):3d}l) "
            f"| kw={r.eq_repo_kw_acc:.4f}[{r.eq_repo_kw_ci_lo:.4f},{r.eq_repo_kw_ci_hi:.4f}](t={int(r.kw_ties):2d}) "
            f"| nk={r.eq_repo_nonkw_acc:.4f}[{r.eq_repo_nonkw_ci_lo:.4f},{r.eq_repo_nonkw_ci_hi:.4f}](t={int(r.nonkw_ties):2d}) "
            f"| diff={fmt_pp_ci(r.eq_repo_diff, r.eq_repo_diff_ci_lo, r.eq_repo_diff_ci_hi)} "
            f"| gw={100*r.grp_w_diff:+.2f} | +/-={int(r.repo_pos)}/{int(r.repo_tie)}/{int(r.repo_neg)}"
        )


if __name__ == "__main__":
    main()
