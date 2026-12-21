"""Strictly offline overlap sensitivity and table builder for the v48 placebo audit.

Reads ONLY bundled sanitized tables (placebo47_git_manifest.csv,
placebo47_groups.csv, placebo47_summary.csv, placebo48_overlap_flags.csv) with
ZERO Git access, ZERO network access, ZERO scikit-learn imports, and ZERO
external mapping-table access.

Preserves all 222 matched groups as the primary diagnostic and evaluates the
178-group non-overlapping sensitivity (excluding any group where either arm
reuses a commit from the locked 240 H1/H2 pairs, without resampling or
rebalancing) using the exact same seed-42, 50,000-replicate equal-repository
paired cluster bootstrap as placebo47.py.

Rebuilds:
  - placebo48_overlap_repos.csv
  - placebo48_overlap_summary.csv
  - ../generated/placebo47.tex

Run from source/evidence/:
    python -X utf8 -B placebo48_overlap.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from placebo47 import (
    SEED,
    REPS,
    SCOPES,
    pair_wins,
    boot_repo_cluster,
    fmt_pp_ci,
    fmt_pp_ci_tex,
)

FLAG_COLS = [
    "kw_commit_overlap",
    "nonkw_commit_overlap",
    "any_commit_overlap",
    "both_commit_overlap",
    "kw_exact_path_pair_overlap",
    "nonkw_exact_path_pair_overlap",
    "kw_same_commit_exact_path_pair",
    "nonkw_same_commit_exact_path_pair",
    "any_exact_path_pair_overlap",
]


def verify_flags_schema(groups: pd.DataFrame, flags: pd.DataFrame) -> None:
    expected_cols = ["group_id", *FLAG_COLS]
    assert list(flags.columns) == expected_cols, f"Unexpected columns: {list(flags.columns)}"
    assert len(flags) == len(groups) == 222
    assert flags["group_id"].is_unique
    assert flags["group_id"].tolist() == groups["group_id"].tolist(), "group_id order mismatch"
    assert not flags.isna().any().any()

    for col in FLAG_COLS:
        vals = set(flags[col].tolist())
        assert vals <= {0, 1}, f"Non-boolean values in {col}: {vals}"

    kw_c = flags["kw_commit_overlap"].astype(int)
    nk_c = flags["nonkw_commit_overlap"].astype(int)
    assert ((kw_c | nk_c) == flags["any_commit_overlap"].astype(int)).all()
    assert ((kw_c & nk_c) == flags["both_commit_overlap"].astype(int)).all()

    kw_pp = flags["kw_exact_path_pair_overlap"].astype(int)
    nk_pp = flags["nonkw_exact_path_pair_overlap"].astype(int)
    assert ((kw_pp | nk_pp) == flags["any_exact_path_pair_overlap"].astype(int)).all()

    kw_sc = flags["kw_same_commit_exact_path_pair"].astype(int)
    nk_sc = flags["nonkw_same_commit_exact_path_pair"].astype(int)
    assert ((kw_sc <= kw_c) & (kw_sc <= kw_pp)).all()
    assert ((nk_sc <= nk_c) & (nk_sc <= nk_pp)).all()


def verify_pure_python(
    merged: pd.DataFrame, sum_df: pd.DataFrame, repos_df: pd.DataFrame
) -> None:
    """Independent pure-Python cross-check of every per-repo and summary metric."""
    recs = merged.to_dict(orient="records")

    def py_win(ct: int, cc: int) -> float:
        return 1.0 if ct > cc else (0.5 if ct == cc else 0.0)

    by_repo_kept: dict[str, list[dict[str, object]]] = {}
    for r in recs:
        if int(r["any_commit_overlap"]) == 0:
            by_repo_kept.setdefault(str(r["repo"]), []).append(r)

    for row in repos_df.itertuples(index=False):
        sub = by_repo_kept.get(str(row.repo), [])
        assert len(sub) == int(row.n_groups_kept), row.repo
        kw_m = sum(py_win(int(x["kw_c_t"]), int(x["kw_c_c"])) for x in sub) / len(sub)
        nk_m = sum(py_win(int(x["nonkw_c_t"]), int(x["nonkw_c_c"])) for x in sub) / len(sub)
        assert abs(kw_m - float(row.kept_kw_acc)) < 1e-14
        assert abs(nk_m - float(row.kept_nonkw_acc)) < 1e-14
        assert abs((kw_m - nk_m) - float(row.kept_diff_kw_minus_nonkw)) < 1e-14

    for row in sum_df.itertuples(index=False):
        sub = [
            r
            for r in recs
            if int(r["any_commit_overlap"]) == 0
            and (row.scope == "Pooled" or str(r["cohort"]) == str(row.scope))
        ]
        assert len(sub) == int(row.n_groups)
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


def build_combined_tex_table(
    sum47_df: pd.DataFrame, sum48_df: pd.DataFrame, out_path: Path
) -> None:
    """Emit compact Table XXV combining v47 primary/sensitivities and v48 no-overlap row."""
    by47 = {(r.regime, r.scope): r for r in sum47_df.itertuples(index=False)}
    by48 = {r.scope: r for r in sum48_df.itertuples(index=False)}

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
        r"\caption{Post-hoc symmetric general-activity placebo diagnostic across all 24 external repositories: parent-reachable 365-day literal-path non-merge commit counts on symmetrically drawn same-cache keyword-touch versus non-keyword-touch commits matched by repository, UTC quarter, and length direction.}",
        r"\label{t:placebo47}\footnotesize",
        r"\renewcommand{\arraystretch}{0.98}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"Regime / Cohort & Repos / Grps (S/L) & Keyword (ties) & Non-kw (ties) & Kw ${}-{}$ Non-kw eq.-repo (pp) [95\% CI] & Grp.-wt.\ (pp) & $+/0/-$\\\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel A. Primary symmetric same-cache sampling (no future screen on either arm; max 5 groups/direction/repo; 18-group H2 shortfall)}}\\\midrule",
        row_line("Pooled (all 24 repos)", by47[("main", "Pooled")]),
        row_line("Holdout-2 (16 repos)", by47[("main", "H2")]),
        row_line("Holdout-1 (8 repos; small $K$)", by47[("main", "H1")]),
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel B. Symmetric paired sensitivities (groups retained only when both arms satisfy the criterion simultaneously; Pooled)}}\\\midrule",
        row_line("No H1/H2 overlap (both arms)", by48["Pooled"]),
        row_line("180d no-kw control (both arms)", by47[("followup180_both_arms", "Pooled")]),
        row_line("Unflagged boundary (both arms)", by47[("unflagged_both_arms", "Pooled")]),
        row_line("Both sides ${>}0$ (both arms)", by47[("active_both_arms", "Pooled")]),
        row_line("Control ${>}0$ (both arms)", by47[("partner_active_both_arms", "Pooled")]),
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Fixed post-hoc diagnostic drawing single-production-file commits symmetrically from the same 24 locked repository caches in 2024-06-01--2026-05-29 UTC (first-parent non-merge, status \texttt{M}, 1--80 diff lines, parent $\ge 30$ SLOC and $\le 250{,}000$ bytes, Holdout-2 regexes applied uniformly, non-equal-SLOC untouched control under smaller-denominator $\le 10\%$ caliper, blind seed-42 hash order capped at 200 candidates/arm and 180 controls/commit, zero commit reuse within this sample, equal short/long counts up to 5/direction/repo). "
        r"Because both arms draw from the same locked caches without pre-excluding locked Holdout-1/Holdout-2 commits, 45/444 arm touches (44 groups) overlap locked commits; Panel~B's first row excludes those 44 groups without resampling or rebalancing (178 groups across all 24 repos, 86 short/92 long; 12 repos lose exact 50:50 balance; H2 $-0.69$ pp $[-11.82,+9.72]$ on 108 groups, H1 $-21.56$ pp $[-43.99,-2.57]$ on 70 groups, small-$K$ descriptive only). "
        r"Neither arm certifies true defect presence or absence (non-keyword commits are not verified defect-free); scores are never differenced against or substituted for the locked 240-pair cohorts. "
        r"Predictor counts parent-reachable non-merge literal-path commits in $(T_p{-}365\mathrm{d},T_p]$ without rename following (half-credit ties; 0 missing lookups; future commits never enter prediction). "
        r"Equal-repository means and unadjusted repository-cluster bootstrap 95\% CIs (50,000 draws, seed 42); $+/0/-$ counts repositories with positive, tied, or negative paired differences; small-$K$ splits ($K=8$) do not support strong inference, and zero-spanning intervals never imply non-inferiority, equivalence, defect specificity, or prospective validation.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    manifest = pd.read_csv(ev / "placebo47_git_manifest.csv")
    groups = pd.read_csv(ev / "placebo47_groups.csv")
    sum47 = pd.read_csv(ev / "placebo47_summary.csv")
    flags = pd.read_csv(ev / "placebo48_overlap_flags.csv")

    verify_flags_schema(groups, flags)

    merged = groups.merge(flags, on="group_id", how="inner", validate="one_to_one")
    assert len(merged) == 222
    both_ok = (merged["kw_hist_ok"] == 1) & (merged["nonkw_hist_ok"] == 1)
    assert both_ok.all()

    merged["win_kw"] = pair_wins(merged["kw_c_t"], merged["kw_c_c"])
    merged["win_nonkw"] = pair_wins(merged["nonkw_c_t"], merged["nonkw_c_c"])
    merged["tie_kw"] = (merged["kw_c_t"] == merged["kw_c_c"]).astype(int)
    merged["tie_nonkw"] = (merged["nonkw_c_t"] == merged["nonkw_c_c"]).astype(int)
    merged["diff_kw_minus_nonkw"] = merged["win_kw"] - merged["win_nonkw"]

    # Per-repo breakdown (all 24 repos)
    repo_rows: list[dict[str, object]] = []
    for m in manifest.itertuples(index=False):
        sub_all = merged[merged["repo"] == m.repo]
        sub_kept = sub_all[sub_all["any_commit_overlap"] == 0]
        assert len(sub_kept) >= 1, f"Repo lost all groups: {m.repo}"
        n_s = int((sub_kept["direction"] == "short").sum())
        n_l = int((sub_kept["direction"] == "long").sum())
        repo_rows.append(
            {
                "repo": m.repo,
                "cohort": m.cohort,
                "language": m.language,
                "n_groups_total": int(len(sub_all)),
                "kw_commit_overlap": int(sub_all["kw_commit_overlap"].sum()),
                "nonkw_commit_overlap": int(sub_all["nonkw_commit_overlap"].sum()),
                "both_commit_overlap": int(sub_all["both_commit_overlap"].sum()),
                "any_commit_overlap_groups": int(sub_all["any_commit_overlap"].sum()),
                "kw_exact_path_pair_overlap": int(sub_all["kw_exact_path_pair_overlap"].sum()),
                "nonkw_exact_path_pair_overlap": int(sub_all["nonkw_exact_path_pair_overlap"].sum()),
                "kw_same_commit_exact_path_pair": int(sub_all["kw_same_commit_exact_path_pair"].sum()),
                "nonkw_same_commit_exact_path_pair": int(sub_all["nonkw_same_commit_exact_path_pair"].sum()),
                "any_exact_path_pair_groups": int(sub_all["any_exact_path_pair_overlap"].sum()),
                "n_groups_kept": int(len(sub_kept)),
                "kept_n_short": n_s,
                "kept_n_long": n_l,
                "kept_direction_imbalanced": int(n_s != n_l),
                "kept_kw_acc": float(sub_kept["win_kw"].mean()),
                "kept_kw_ties": int(sub_kept["tie_kw"].sum()),
                "kept_nonkw_acc": float(sub_kept["win_nonkw"].mean()),
                "kept_nonkw_ties": int(sub_kept["tie_nonkw"].sum()),
                "kept_diff_kw_minus_nonkw": float(sub_kept["diff_kw_minus_nonkw"].mean()),
            }
        )
    repos_df = pd.DataFrame(repo_rows)

    # Summary across Pooled, H2, H1
    sum_rows: list[dict[str, object]] = []
    for scope in SCOPES:
        sub_all = merged if scope == "Pooled" else merged[merged["cohort"] == scope]
        sub_kept = sub_all[sub_all["any_commit_overlap"] == 0]
        r_scope = repos_df if scope == "Pooled" else repos_df[repos_df["cohort"] == scope]
        st = boot_repo_cluster(sub_kept, seed=SEED, reps=REPS)
        small_note = (
            "small_repo_cluster_descriptive_only" if int(st["n_repos"]) < 12 else "unadjusted_cluster_ci"
        )
        sum_rows.append(
            {
                "regime": "no_h1h2_commit_overlap_both_arms",
                "regime_label": "No H1/H2 commit overlap (both arms)",
                "scope": scope,
                "n_groups_total": int(len(sub_all)),
                "n_touches_total": int(2 * len(sub_all)),
                "kw_commit_overlap": int(sub_all["kw_commit_overlap"].sum()),
                "nonkw_commit_overlap": int(sub_all["nonkw_commit_overlap"].sum()),
                "commit_overlap_touches_total": int(
                    sub_all["kw_commit_overlap"].sum() + sub_all["nonkw_commit_overlap"].sum()
                ),
                "both_commit_overlap_groups": int(sub_all["both_commit_overlap"].sum()),
                "any_commit_overlap_groups": int(sub_all["any_commit_overlap"].sum()),
                "kw_exact_path_pair_overlap": int(sub_all["kw_exact_path_pair_overlap"].sum()),
                "nonkw_exact_path_pair_overlap": int(sub_all["nonkw_exact_path_pair_overlap"].sum()),
                "exact_path_pair_touches_total": int(
                    sub_all["kw_exact_path_pair_overlap"].sum()
                    + sub_all["nonkw_exact_path_pair_overlap"].sum()
                ),
                "any_exact_path_pair_groups": int(sub_all["any_exact_path_pair_overlap"].sum()),
                "kw_same_commit_exact_path_pair": int(sub_all["kw_same_commit_exact_path_pair"].sum()),
                "nonkw_same_commit_exact_path_pair": int(sub_all["nonkw_same_commit_exact_path_pair"].sum()),
                "n_repos_direction_imbalanced": int(r_scope["kept_direction_imbalanced"].sum()),
                **st,
                "small_cluster_note": small_note,
            }
        )
    sum_df = pd.DataFrame(sum_rows)

    verify_pure_python(merged, sum_df, repos_df)

    repos_df.to_csv(ev / "placebo48_overlap_repos.csv", index=False)
    sum_df.to_csv(ev / "placebo48_overlap_summary.csv", index=False)
    build_combined_tex_table(sum47, sum_df, ev.parent / "generated/placebo47.tex")

    for r in sum_df.itertuples(index=False):
        print(
            f"  no_overlap | {r.scope:6s} | K={int(r.n_repos):2d} G={int(r.n_groups):3d}/{int(r.n_groups_total):3d} "
            f"({int(r.n_short):2d}s/{int(r.n_long):2d}l, imb={int(r.n_repos_direction_imbalanced):2d}) "
            f"| ov_t={int(r.commit_overlap_touches_total)}/{int(r.n_touches_total)} (kw={int(r.kw_commit_overlap)},nk={int(r.nonkw_commit_overlap)},grp={int(r.any_commit_overlap_groups)}) "
            f"| pp={int(r.exact_path_pair_touches_total)} (sc={int(r.kw_same_commit_exact_path_pair)+int(r.nonkw_same_commit_exact_path_pair)}) "
            f"| kw={r.eq_repo_kw_acc:.4f}(t={int(r.kw_ties):2d}) nk={r.eq_repo_nonkw_acc:.4f}(t={int(r.nonkw_ties):2d}) "
            f"| diff={fmt_pp_ci(r.eq_repo_diff, r.eq_repo_diff_ci_lo, r.eq_repo_diff_ci_hi)} "
            f"| gw={100*r.grp_w_diff:+.2f} | +/-={int(r.repo_pos)}/{int(r.repo_tie)}/{int(r.repo_neg)}"
        )


if __name__ == "__main__":
    main()
