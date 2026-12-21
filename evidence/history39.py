"""Post-hoc cheap visible-history controls and 39-tie replay audit (v39).

POST-HOC PROTOCOL SPECIFICATION (recorded prior to production generation):
- Status: Post-hoc offline descriptive sensitivity audit on the 240 external
  modern candidate-fix pairs across 24 repositories (Holdout-1: 8 repos, 80
  pairs; Holdout-2: 16 repos, 160 pairs; 10 pairs/repo, 5 shorter + 5 longer).
  Not pre-registered, non-causal, no winner selection, and no statistical
  significance or deployment cost-benefit claims.
- Inputs and alignment:
  * Locked primary pair tables (exact same sources as tiebreak28.py):
      - src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv
      - src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv
      - inputs/phase3/pair_scores_pooled24_astra.csv
      - tiebreak28_summary.csv (parity cross-check < 1e-12)
  * Bundled anonymous visible-history aggregate counts:
      - history39_counts.csv (extracted from local Git caches via
        history_extract39.py; no network or Git access needed offline).
  * Strict alignment by pair_id AND exact repo/cohort verification across all
    240 pairs. Locked primary baseline is strictly `cb`/`cc` (`hist`, 8+31=39
    ties). Initial builder-table columns `builder_buggy`/`builder_clean`
    (renamed from frozen_buggy/frozen_clean) differ from locked `cb`/`cc` on
    0 H1 + 34 H2 pairs (6 H2 win changes from post-access harmonization) and
    are audited for provenance ONLY -- never substituted for the locked
    baseline.
- Visible-history extraction semantics (history_extract39.py):
  * Starts from each candidate fix commit's actual first parent (`commit^1 ==
    parent_sha`), retains only non-merge commits reachable from `parent_sha`,
    and filters by committer timestamp `(parent_ts - 365d, parent_ts]` on
    literal file paths without rename following (`git log --full-history
    --no-merges --no-renames`). Analyzes visible local Git history only;
    cannot certify complete unshallow histories or non-fix placebos.
  * Five cheap controls (higher wins, half-credit for ties):
    1. `commits_12m`: same-definition 12-month non-merge visible commit count.
       Differs from locked `cb`/`cc` on 10 H1 + 9 H2 pairs (1 H1 + 1 H2 win
       changes canceling to 0.00 pp pooled); kept strictly separate from locked
       PriorCommits-12m without attributing discrepancies to a single cause.
    2. `churn_12m`: total added + deleted lines in `(t - 365d, t]`.
    3. `authors_12m`: count of distinct lowercased raw author email strings in
       `(t - 365d, t]` (NOT unique people; no identities exported).
    4. `recent90`: non-merge commits in the last 90 days `(t - 90d, t]`.
    5. `lag30`: non-merge commits excluding the last 30 days `(t - 365d, t - 30d]`.
- Coverage warning and common-support sensitivity:
  * Flag pairs with `shallow_inside > 0` or `older == 0`: exact 5 H1 + 9 H2 =
    14 pairs across 4 repos (eclipse-vertx__vert.x 1, numpy__numpy 4,
    aio-libs__aiohttp 8 [including 1 with older==0], pydata__xarray 1).
  * Retain full 240-pair cohort (80 H1 / 8 repos, 160 H2 / 16 repos, 240 / 24
    repos) as primary analysis, and report clean-coverage common-support
    sensitivity excluding those 14 pairs under equal-repository weighting with
    explicit denominators (75 pairs / 8 repos in H1; 151 pairs / 16 repos in
    H2; 226 pairs / 24 repos pooled; all 24 repos remain supported, with
    aio-libs__aiohttp reduced to 2/10 pairs and numpy__numpy to 6/10).
- Two distinct regimes (never conflated):
  * Direct replacement: score all 240 pairs (and 226 clean-coverage pairs)
    directly using each cheap control; report H1, H2, Pooled-24 equal-repo
    means, half-credit ties, and paired 24-repository differences vs locked
    PriorCommits-12m and vs same-definition 12m commits with unadjusted
    50,000-replicate seed-42 repository-cluster bootstrap 95% CIs.
  * Tie-only replay on the same 39 locked history ties (201 strict locked
    decisions unchanged; 8 H1 + 31 H2 ties clustered across 19 repos -- NOT
    independent trials): resolve only the 39 ties using each cheap control
    (remaining ties still earn 0.5) and compare against direct Astra tie-only
    (noting uniform 0.5 fallback parity). Report exact numerators out of 39
    and decomposed into `cb == cc == 0` (12 ties: 0 H1 + 12 H2 across 6 repos)
    and `cb == cc > 0` (27 ties: 8 H1 + 19 H2 across 16 repos), plus paired
    24-repo bootstrap 95% CIs (50,000 reps, seed 42, unadjusted) vs locked
    History and vs Astra, and clean-coverage sensitivity (38 remaining ties).

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B history39.py

Outputs:
  - history39_pairs.csv
  - history39_summary.csv
  - ../generated/history39.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
REPS = 50000

CONTROLS = [
    ("commits_12m", "Same-def 12m commits", "commits_buggy", "commits_clean"),
    ("churn_12m", "12m churn (add+del)", "churn_buggy", "churn_clean"),
    ("authors_12m", "12m raw author emails", "authors_buggy", "authors_clean"),
    ("recent90", "Recent 90d commits", "recent90_buggy", "recent90_clean"),
    ("lag30", "Lag-30d commits", "lag30_buggy", "lag30_clean"),
]


def read_indexed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, float_precision="round_trip").set_index("pair_id")
    assert df.index.is_unique, f"Duplicate pair_id in {path}"
    return df


def wins(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series | float) -> np.ndarray:
    return 0.5 + 0.5 * np.sign(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def repo_equal_stats(
    s: pd.Series,
    repos: pd.Series,
    cohorts: pd.Series,
    exact_ten: bool,
) -> dict[str, float | int]:
    """Compute equal-repository H1/H2/Pooled-24 means and 24-repo bootstrap CI."""
    if exact_ten:
        # Every repo has exactly 10 pairs -> exact doubled-win integer arithmetic avoids 1-ULP sum drift
        repo_int = np.rint((s * 2.0).groupby(repos, sort=True).sum()).astype(int)
        assert len(repo_int) == 24
        rm = repo_int.to_numpy(dtype=np.float64) / 20.0
        p24_mean = float(int(repo_int.sum()) / 480.0)
        h1_mask = cohorts == "H1"
        h2_mask = cohorts == "H2"
        h1_mean = float(int(np.rint(s[h1_mask].sum() * 2.0)) / 160.0)
        h2_mean = float(int(np.rint(s[h2_mask].sum() * 2.0)) / 320.0)
    else:
        rm_s = s.groupby(repos, sort=True).mean()
        assert len(rm_s) == 24
        rm = rm_s.to_numpy(dtype=np.float64)
        p24_mean = float(rm.mean())
        h1_mask = cohorts == "H1"
        h2_mask = cohorts == "H2"
        h1_rm = s[h1_mask].groupby(repos[h1_mask], sort=True).mean()
        h2_rm = s[h2_mask].groupby(repos[h2_mask], sort=True).mean()
        assert len(h1_rm) == 8 and len(h2_rm) == 16
        h1_mean = float(h1_rm.mean())
        h2_mean = float(h2_rm.mean())
    lo, hi = boot_ci(rm)
    return {
        "h1_mean": h1_mean,
        "h2_mean": h2_mean,
        "p24_mean": p24_mean,
        "p24_ci_lo": lo,
        "p24_ci_hi": hi,
    }


def paired_repo_diff(
    a: pd.Series,
    b: pd.Series,
    repos: pd.Series,
    exact_ten: bool,
) -> dict[str, float | int]:
    """Compute paired equal-repository mean difference (a - b) and 24-repo bootstrap CI."""
    diff = a - b
    if exact_ten:
        d_int_s = (diff * 2.0).groupby(repos, sort=True).sum()
        assert np.allclose(d_int_s, np.rint(d_int_s), atol=1e-12)
        d_int = np.rint(d_int_s).astype(int).to_numpy()
        assert len(d_int) == 24
        d_vec = d_int.astype(np.float64) / 20.0
        delta = float(int(d_int.sum()) / 480.0)
        pos = int((d_int > 0).sum())
        zer = int((d_int == 0).sum())
        neg = int((d_int < 0).sum())
    else:
        d_s = diff.groupby(repos, sort=True).mean()
        assert len(d_s) == 24
        d_vec = d_s.to_numpy(dtype=np.float64)
        delta = float(d_vec.mean())
        pos = int((d_vec > 1e-12).sum())
        zer = int((np.abs(d_vec) <= 1e-12).sum())
        neg = int((d_vec < -1e-12).sum())
    lo, hi = boot_ci(d_vec)
    return {
        "delta": delta,
        "ci_lo": lo,
        "ci_hi": hi,
        "repo_pos": pos,
        "repo_tie": zer,
        "repo_neg": neg,
    }


def verify_pure_python(
    pairs_df: pd.DataFrame,
    sum_df: pd.DataFrame,
) -> None:
    """Independent pure-Python cross-check of all direct and tie-only means & counts."""
    records = pairs_df.to_dict(orient="records")
    assert len(records) == 240

    def py_repo_mean(subset: list[dict[str, object]], col: str) -> float:
        by_repo: dict[str, list[float]] = {}
        for r in subset:
            by_repo.setdefault(str(r["repo"]), []).append(float(r[col]))
        return sum(sum(v) / len(v) for v in by_repo.values()) / len(by_repo)

    full = records
    clean = [r for r in records if int(r["coverage_warning"]) == 0]
    assert len(clean) == 226

    col_map_direct = {
        "locked_prior": "locked_hist",
        "commits_12m": "direct_commits_12m",
        "churn_12m": "direct_churn_12m",
        "authors_12m": "direct_authors_12m",
        "recent90": "direct_recent90",
        "lag30": "direct_lag30",
    }
    col_map_tb = {
        "locked_prior": "locked_hist",
        "commits_12m": "tb_commits_12m",
        "churn_12m": "tb_churn_12m",
        "authors_12m": "tb_authors_12m",
        "recent90": "tb_recent90",
        "lag30": "tb_lag30",
        "astra_direct": "tb_astra_direct",
        "astra_fb05": "tb_astra_fb05",
    }

    for r in sum_df.itertuples(index=False):
        mode = str(r.mode)
        rule = str(r.rule)
        sub = full if mode.endswith("full240") else clean
        col = col_map_direct[rule] if mode.startswith("direct_") else col_map_tb[rule]
        p24 = py_repo_mean(sub, col)
        h1 = py_repo_mean([x for x in sub if x["cohort"] == "H1"], col)
        h2 = py_repo_mean([x for x in sub if x["cohort"] == "H2"], col)
        assert abs(p24 - float(r.p24_acc)) < 1e-14, (mode, rule, p24, r.p24_acc)
        assert abs(h1 - float(r.h1_acc)) < 1e-14, (mode, rule, h1, r.h1_acc)
        assert abs(h2 - float(r.h2_acc)) < 1e-14, (mode, rule, h2, r.h2_acc)
        if mode.startswith("tiebreak_"):
            ties_sub = [x for x in sub if int(x["is_locked_tie"]) == 1]
            z_sub = [x for x in ties_sub if str(x["locked_tie_stratum"]) == "zero"]
            nz_sub = [x for x in ties_sub if str(x["locked_tie_stratum"]) == "nonzero"]
            assert abs(sum(float(x[col]) for x in ties_sub) - float(r.tie_wins)) < 1e-12
            assert abs(sum(float(x[col]) for x in z_sub) - float(r.tie_wins_zero)) < 1e-12
            assert abs(sum(float(x[col]) for x in nz_sub) - float(r.tie_wins_nonzero)) < 1e-12


def fmt_pp_ci(delta: float, lo: float, hi: float) -> str:
    return f"{100.0 * delta:+.2f} [{100.0 * lo:+.2f}, {100.0 * hi:+.2f}]"


def build_tex_table(sum_df: pd.DataFrame, out_path: Path) -> None:
    """Emit compact three-panel LaTeX table generated/history39.tex."""
    by_key = {(r.mode, r.rule): r for r in sum_df.itertuples(index=False)}

    direct_order = [
        ("locked_prior", "Locked PriorCommits-12m"),
        ("commits_12m", "Literal-path 12m count"),
        ("churn_12m", "12m churn (add+del)"),
        ("authors_12m", "12m raw author emails"),
        ("recent90", "Recent 90d commits"),
        ("lag30", r"335d (excl.\ last 30d)"),
    ]
    tb_order = [
        ("locked_prior", "Locked History (ties = 0.5)"),
        ("commits_12m", "Literal-path 12m count"),
        ("churn_12m", "12m churn (add+del)"),
        ("authors_12m", "12m raw author emails"),
        ("recent90", "Recent 90d commits"),
        ("lag30", r"335d (excl.\ last 30d)"),
        ("astra_direct", "Astra (direct)"),
        ("astra_fb05", "Astra (0.5 fallback)"),
    ]

    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Post-hoc cheap visible-history controls across the 240 external pairs (24 repositories): direct replacement (Panels A--B) versus tie-only replay on the same 39 locked history ties (Panel C).}",
        r"\label{t:history39}\footnotesize",
        r"\renewcommand{\arraystretch}{0.98}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lrrrrcc@{}}\toprule",
        r"\multicolumn{7}{@{}l}{\textit{Panel A. Direct replacement on full cohort (240 pairs: H1 80/8 repos, H2 160/16 repos; equal-repo = equal-pair)}}\\\midrule",
        r"Visible-history control & H1 & H2 & P24 (ties) & P24 [95\% CI] & vs.\ Locked (pp) [95\% CI] & vs.\ Lit.-12m (pp) [95\% CI]\\\midrule",
    ]
    for key, label in direct_order:
        r = by_key[("direct_full240", key)]
        vs_l = "--" if key == "locked_prior" else fmt_pp_ci(r.delta_vs_locked, r.ci_lo_vs_locked, r.ci_hi_vs_locked)
        vs_c = "--" if key == "commits_12m" else fmt_pp_ci(r.delta_vs_c12m, r.ci_lo_vs_c12m, r.ci_hi_vs_c12m)
        lines.append(
            f"{label} & {r.h1_acc:.4f} & {r.h2_acc:.4f} & {r.p24_acc:.4f} ({int(r.p24_ties)}) & "
            f"[{r.p24_ci_lo:.4f}, {r.p24_ci_hi:.4f}] & {vs_l} & {vs_c}\\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel B. Unflagged subset with no flagged boundary (226 pairs: H1 75/8, H2 151/16 repos; equal-repo; excl.\ 14 flagged pairs)}}\\\midrule",
    ]
    for key, label in direct_order:
        r = by_key[("direct_clean226", key)]
        vs_l = "--" if key == "locked_prior" else fmt_pp_ci(r.delta_vs_locked, r.ci_lo_vs_locked, r.ci_hi_vs_locked)
        vs_c = "--" if key == "commits_12m" else fmt_pp_ci(r.delta_vs_c12m, r.ci_lo_vs_c12m, r.ci_hi_vs_c12m)
        lines.append(
            f"{label} & {r.h1_acc:.4f} & {r.h2_acc:.4f} & {r.p24_acc:.4f} ({int(r.p24_ties)}) & "
            f"[{r.p24_ci_lo:.4f}, {r.p24_ci_hi:.4f}] & {vs_l} & {vs_c}\\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lrrrrrrcc@{}}\toprule",
        r"\multicolumn{9}{@{}l}{\textit{Panel C. Tie-only replay on the same 39 locked history ties (201 strict decisions unchanged; 8 H1 + 31 H2 ties across 19 repos, not independent)}}\\\midrule",
        r"Tie-break rule (39 ties) & H1 & H2 & P24 & All /39 (rem.) & $0/0$ (/12) & ${>}0$ (/27) & vs.\ Locked (pp) [95\% CI] & vs.\ Astra (pp) [95\% CI]\\\midrule",
    ]
    for key, label in tb_order:
        r = by_key[("tiebreak_full240", key)]
        vs_l = "--" if key == "locked_prior" else fmt_pp_ci(r.delta_vs_locked, r.ci_lo_vs_locked, r.ci_hi_vs_locked)
        vs_a = "--" if key == "astra_direct" else fmt_pp_ci(r.delta_vs_astra, r.ci_lo_vs_astra, r.ci_hi_vs_astra)
        if key == "astra_direct":
            lines.append(r"\midrule")
        lines.append(
            f"{label} & {r.h1_acc:.4f} & {r.h2_acc:.4f} & {r.p24_acc:.4f} & "
            f"{r.tie_wins:.1f} ({int(r.rem_ties)}) & {r.tie_wins_zero:.1f} & {r.tie_wins_nonzero:.1f} & "
            f"{vs_l} & {vs_a}\\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Post-hoc offline visible-history audit; higher wins, half-credit ties, unadjusted 24-repository cluster bootstrap 95\% CIs (50,000 replicates, seed 42). "
        r"The five new controls share a first-parent, non-merge, literal-path extraction over committer time $(T_p{-}365\mathrm{d},T_p]$ without rename following; 335d (excl.\ last 30d) uses $(T_p{-}365\mathrm{d},T_p{-}30\mathrm{d}]$ (not a shifted 12-month window), and raw author emails count distinct lowercased email strings rather than unique people. "
        r"Locked PriorCommits-12m retains the locked lineage-followed baseline; only literal-path 12-month commit counts cross-check against it (10 H1 + 9 H2 count differences, flipping 1+1 wins that cancel to 0.00 pp pooled). "
        r"Panel B excludes 14 pairs with a shallow-clone boundary inside the 365-day window or no reachable pre-window ancestor (all 24 repositories remain supported; absence of a flag does not prove complete, unshallow history). "
        r"Panel C separates tie-only replay on the 39 locked ties (12 zero-history, 27 nonzero across 19 repositories) from Panel A; Astra tie-breaking is a post-hoc contrast on already selected scores (uniform 0.5 fallback matches direct Astra at 28.0/39). No winner selection, significance, or deployment gain is claimed.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent

    # 1. Load locked pair tables (exact same sources as tiebreak28.py)
    h1 = read_indexed(ev / "src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv")
    h2 = read_indexed(ev / "src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv")
    h1["cohort"] = "H1"
    h2["cohort"] = "H2"
    w = pd.concat([h1, h2])
    assert len(w) == 240 and w.index.is_unique and w["repo"].nunique() == 24
    assert (w.groupby("repo").size() == 10).all()
    assert (w.groupby("repo")["buggy_is_shorter"].sum() == 5).all()

    astra = read_indexed(ev / "inputs/phase3/pair_scores_pooled24_astra.csv").loc[w.index]
    for col in ("repo", "cb", "cc", "hist"):
        assert w[col].equals(astra[col]), f"Astra mismatch on {col}"

    # 2. Load bundled anonymous visible-history counts and verify strict pair_id + repo + cohort alignment
    c39 = read_indexed(ev / "history39_counts.csv")
    assert "frozen_buggy" not in c39.columns and "frozen_clean" not in c39.columns
    assert "builder_buggy" in c39.columns and "builder_clean" in c39.columns
    assert set(c39.index) == set(w.index)
    c39 = c39.loc[w.index]
    assert c39["repo"].equals(w["repo"]), "Repo mismatch between history39_counts.csv and locked pair tables"
    assert c39["cohort"].equals(w["cohort"]), "Cohort mismatch between history39_counts.csv and locked pair tables"
    assert int(c39.isna().sum().sum()) == 0

    # 3. Verify locked baseline, builder discrepancy (0+34), same-def 12m discrepancy (10+9), and coverage warnings (5+9)
    H = w["hist"].astype(np.float64)
    assert np.array_equal(wins(w["cb"], w["cc"]), H.to_numpy())
    tie = w["cb"] == w["cc"]
    assert tie.equals(H == 0.5)
    assert int(tie.sum()) == 39
    assert int(tie[w["cohort"] == "H1"].sum()) == 8 and int(tie[w["cohort"] == "H2"].sum()) == 31
    tie_zero = tie & (w["cb"] == 0)
    tie_pos = tie & (w["cb"] > 0)
    assert int(tie_zero.sum()) == 12 and int(tie_zero[w["cohort"] == "H1"].sum()) == 0 and int(tie_zero[w["cohort"] == "H2"].sum()) == 12
    assert int(tie_pos.sum()) == 27 and int(tie_pos[w["cohort"] == "H1"].sum()) == 8 and int(tie_pos[w["cohort"] == "H2"].sum()) == 19
    assert int(w.loc[tie, "repo"].nunique()) == 19
    assert int(w.loc[tie_zero, "repo"].nunique()) == 6
    assert int(w.loc[tie_pos, "repo"].nunique()) == 16

    builder_diff = (c39["builder_buggy"] != w["cb"]) | (c39["builder_clean"] != w["cc"])
    assert int(builder_diff[w["cohort"] == "H1"].sum()) == 0
    assert int(builder_diff[w["cohort"] == "H2"].sum()) == 34
    builder_win_diff = pd.Series(wins(c39["builder_buggy"], c39["builder_clean"]), index=w.index) != H
    assert int(builder_win_diff[w["cohort"] == "H1"].sum()) == 0
    assert int(builder_win_diff[w["cohort"] == "H2"].sum()) == 6

    commits_diff = (c39["commits_buggy"] != w["cb"]) | (c39["commits_clean"] != w["cc"])
    assert int(commits_diff[w["cohort"] == "H1"].sum()) == 10
    assert int(commits_diff[w["cohort"] == "H2"].sum()) == 9
    assert int(commits_diff[tie].sum()) == 0, "Same-def 12m must agree with locked cb/cc on all 39 locked ties"

    cov_warn = (c39["shallow_inside"] > 0) | (c39["older"] == 0)
    assert int(cov_warn[w["cohort"] == "H1"].sum()) == 5
    assert int(cov_warn[w["cohort"] == "H2"].sum()) == 9
    assert int((c39["shallow_inside"] > 0).sum()) == 14
    assert int((c39["older"] == 0).sum()) == 1
    assert int(cov_warn[tie].sum()) == 1
    ok = ~cov_warn
    assert int(ok.sum()) == 226
    assert int(ok[w["cohort"] == "H1"].sum()) == 75 and int(ok[w["cohort"] == "H2"].sum()) == 151
    assert int(w.loc[ok, "repo"].nunique()) == 24

    # 4. Build direct replacement and tie-only replay win vectors
    direct_sigs: dict[str, pd.Series] = {"locked_prior": H.copy()}
    for key, _, bcol, ccol in CONTROLS:
        direct_sigs[key] = pd.Series(wins(c39[bcol], c39[ccol]), index=w.index)

    # Confirm exact 1+1 win flips between commits_12m and locked_prior
    c12_win_diff = direct_sigs["commits_12m"] != H
    assert int(c12_win_diff[w["cohort"] == "H1"].sum()) == 1
    assert int(c12_win_diff[w["cohort"] == "H2"].sum()) == 1
    assert abs(float((direct_sigs["commits_12m"] - H).sum())) < 1e-12

    # Confirm all 12 zero-history ties remain 0 vs 0 on every cheap visible-history control
    for key, _, bcol, ccol in CONTROLS:
        assert int(c39.loc[tie_zero, bcol].max()) == 0 and int(c39.loc[tie_zero, ccol].max()) == 0
        assert (direct_sigs[key][tie_zero] == 0.5).all()

    astra_direct_sig = astra["win"].astype(np.float64)
    astra_fb05_sig = astra_direct_sig.where(astra["complete"] == 1, 0.5)
    tb_sigs: dict[str, pd.Series] = {"locked_prior": H.copy()}
    for key, _, _, _ in CONTROLS:
        tb_sigs[key] = H.where(~tie, direct_sigs[key])
    tb_sigs["astra_direct"] = H.where(~tie, astra_direct_sig)
    tb_sigs["astra_fb05"] = H.where(~tie, astra_fb05_sig)

    for key, s in tb_sigs.items():
        assert s[~tie].equals(H[~tie]), f"Non-tie altered in {key}"

    # Cross-check parity with tiebreak28_summary.csv (<1e-12)
    tb28 = pd.read_csv(ev / "tiebreak28_summary.csv", float_precision="round_trip").set_index("rule")
    for k_here, k_28 in [("locked_prior", "history"), ("astra_direct", "astra"), ("astra_fb05", "astra_fb05")]:
        st_here = repo_equal_stats(tb_sigs[k_here], w["repo"], w["cohort"], exact_ten=True)
        assert abs(st_here["p24_mean"] - float(tb28.loc[k_28, "p24_acc"])) < 1e-12
        assert abs(st_here["h1_mean"] - float(tb28.loc[k_28, "h1_acc"])) < 1e-12
        assert abs(st_here["h2_mean"] - float(tb28.loc[k_28, "h2_acc"])) < 1e-12
        assert abs(float(tb_sigs[k_here][tie].sum()) - float(tb28.loc[k_28, "p24_tie_wins"])) < 1e-12

    # 5. Write pair-level ledger history39_pairs.csv
    stratum = np.where(~tie, "none", np.where(tie_zero, "zero", "nonzero"))
    pairs_out = pd.DataFrame(
        {
            "pair_id": w.index,
            "repo": w["repo"].to_numpy(),
            "cohort": w["cohort"].to_numpy(),
            "buggy_is_shorter": w["buggy_is_shorter"].astype(int).to_numpy(),
            "locked_cb": w["cb"].astype(int).to_numpy(),
            "locked_cc": w["cc"].astype(int).to_numpy(),
            "locked_hist": H.to_numpy(),
            "builder_buggy": c39["builder_buggy"].astype(int).to_numpy(),
            "builder_clean": c39["builder_clean"].astype(int).to_numpy(),
            "builder_diff_locked": builder_diff.astype(int).to_numpy(),
            "parent_ts": c39["parent_ts"].astype(int).to_numpy(),
            "shallow_inside": c39["shallow_inside"].astype(int).to_numpy(),
            "older": c39["older"].astype(int).to_numpy(),
            "coverage_warning": cov_warn.astype(int).to_numpy(),
            "commits_buggy": c39["commits_buggy"].astype(int).to_numpy(),
            "commits_clean": c39["commits_clean"].astype(int).to_numpy(),
            "commits_diff_locked": commits_diff.astype(int).to_numpy(),
            "churn_buggy": c39["churn_buggy"].astype(int).to_numpy(),
            "churn_clean": c39["churn_clean"].astype(int).to_numpy(),
            "authors_buggy": c39["authors_buggy"].astype(int).to_numpy(),
            "authors_clean": c39["authors_clean"].astype(int).to_numpy(),
            "recent90_buggy": c39["recent90_buggy"].astype(int).to_numpy(),
            "recent90_clean": c39["recent90_clean"].astype(int).to_numpy(),
            "lag30_buggy": c39["lag30_buggy"].astype(int).to_numpy(),
            "lag30_clean": c39["lag30_clean"].astype(int).to_numpy(),
            "direct_commits_12m": direct_sigs["commits_12m"].to_numpy(),
            "direct_churn_12m": direct_sigs["churn_12m"].to_numpy(),
            "direct_authors_12m": direct_sigs["authors_12m"].to_numpy(),
            "direct_recent90": direct_sigs["recent90"].to_numpy(),
            "direct_lag30": direct_sigs["lag30"].to_numpy(),
            "is_locked_tie": tie.astype(int).to_numpy(),
            "locked_tie_stratum": stratum,
            "astra_direct_win": astra_direct_sig.to_numpy(),
            "astra_complete": astra["complete"].astype(int).to_numpy(),
            "tb_commits_12m": tb_sigs["commits_12m"].to_numpy(),
            "tb_churn_12m": tb_sigs["churn_12m"].to_numpy(),
            "tb_authors_12m": tb_sigs["authors_12m"].to_numpy(),
            "tb_recent90": tb_sigs["recent90"].to_numpy(),
            "tb_lag30": tb_sigs["lag30"].to_numpy(),
            "tb_astra_direct": tb_sigs["astra_direct"].to_numpy(),
            "tb_astra_fb05": tb_sigs["astra_fb05"].to_numpy(),
        }
    )
    assert len(pairs_out) == 240
    pairs_out.to_csv(ev / "history39_pairs.csv", index=False)

    # 6. Build summary ledger history39_summary.csv
    labels = {
        "locked_prior": "Locked PriorCommits-12m",
        "commits_12m": "Same-def 12m commits",
        "churn_12m": "12m churn (add+del)",
        "authors_12m": "12m raw author emails",
        "recent90": "Recent 90d commits",
        "lag30": "Lag-30d commits",
        "astra_direct": "Astra (direct)",
        "astra_fb05": "Astra (0.5 fallback)",
    }
    sum_rows: list[dict[str, object]] = []

    # Direct replacement: full 240 & clean-coverage 226
    for mode, mask, exact_ten in [
        ("direct_full240", pd.Series(True, index=w.index), True),
        ("direct_clean226", ok, False),
    ]:
        sub_w = w.loc[mask]
        h1_n = int((sub_w["cohort"] == "H1").sum())
        h2_n = int((sub_w["cohort"] == "H2").sum())
        p24_n = int(len(sub_w))
        ref_lock = direct_sigs["locked_prior"].loc[mask]
        ref_c12 = direct_sigs["commits_12m"].loc[mask]
        for key in ["locked_prior", *[c[0] for c in CONTROLS]]:
            s = direct_sigs[key].loc[mask]
            st_m = repo_equal_stats(s, sub_w["repo"], sub_w["cohort"], exact_ten=exact_ten)
            dl = paired_repo_diff(s, ref_lock, sub_w["repo"], exact_ten=exact_ten)
            dc = paired_repo_diff(s, ref_c12, sub_w["repo"], exact_ten=exact_ten)
            sum_rows.append(
                {
                    "mode": mode,
                    "rule": key,
                    "label": labels[key],
                    "n_pairs_h1": h1_n,
                    "n_repos_h1": 8,
                    "n_pairs_h2": h2_n,
                    "n_repos_h2": 16,
                    "n_pairs_p24": p24_n,
                    "n_repos_p24": 24,
                    "h1_acc": st_m["h1_mean"],
                    "h2_acc": st_m["h2_mean"],
                    "p24_acc": st_m["p24_mean"],
                    "p24_ci_lo": st_m["p24_ci_lo"],
                    "p24_ci_hi": st_m["p24_ci_hi"],
                    "h1_ties": int((s[sub_w["cohort"] == "H1"] == 0.5).sum()),
                    "h2_ties": int((s[sub_w["cohort"] == "H2"] == 0.5).sum()),
                    "p24_ties": int((s == 0.5).sum()),
                    "delta_vs_locked": dl["delta"],
                    "ci_lo_vs_locked": dl["ci_lo"],
                    "ci_hi_vs_locked": dl["ci_hi"],
                    "repo_pos_vs_locked": dl["repo_pos"],
                    "repo_tie_vs_locked": dl["repo_tie"],
                    "repo_neg_vs_locked": dl["repo_neg"],
                    "delta_vs_c12m": dc["delta"],
                    "ci_lo_vs_c12m": dc["ci_lo"],
                    "ci_hi_vs_c12m": dc["ci_hi"],
                    "repo_pos_vs_c12m": dc["repo_pos"],
                    "repo_tie_vs_c12m": dc["repo_tie"],
                    "repo_neg_vs_c12m": dc["repo_neg"],
                    "n_locked_ties": int(tie.loc[mask].sum()),
                    "tie_wins": np.nan,
                    "rem_ties": np.nan,
                    "n_zero_ties": int(tie_zero.loc[mask].sum()),
                    "tie_wins_zero": np.nan,
                    "rem_ties_zero": np.nan,
                    "n_nonzero_ties": int(tie_pos.loc[mask].sum()),
                    "tie_wins_nonzero": np.nan,
                    "rem_ties_nonzero": np.nan,
                    "delta_vs_astra": np.nan,
                    "ci_lo_vs_astra": np.nan,
                    "ci_hi_vs_astra": np.nan,
                    "repo_pos_vs_astra": np.nan,
                    "repo_tie_vs_astra": np.nan,
                    "repo_neg_vs_astra": np.nan,
                }
            )

    # Tie-only replay on locked history ties: full 240 (39 ties) & clean-coverage 226 (38 ties)
    for mode, mask, exact_ten in [
        ("tiebreak_full240", pd.Series(True, index=w.index), True),
        ("tiebreak_clean226", ok, False),
    ]:
        sub_w = w.loc[mask]
        h1_n = int((sub_w["cohort"] == "H1").sum())
        h2_n = int((sub_w["cohort"] == "H2").sum())
        p24_n = int(len(sub_w))
        sub_tie = tie.loc[mask]
        sub_tz = tie_zero.loc[mask]
        sub_tp = tie_pos.loc[mask]
        ref_lock = tb_sigs["locked_prior"].loc[mask]
        ref_astra = tb_sigs["astra_direct"].loc[mask]
        for key in ["locked_prior", *[c[0] for c in CONTROLS], "astra_direct", "astra_fb05"]:
            s = tb_sigs[key].loc[mask]
            st_m = repo_equal_stats(s, sub_w["repo"], sub_w["cohort"], exact_ten=exact_ten)
            dl = paired_repo_diff(s, ref_lock, sub_w["repo"], exact_ten=exact_ten)
            da = paired_repo_diff(s, ref_astra, sub_w["repo"], exact_ten=exact_ten)
            sum_rows.append(
                {
                    "mode": mode,
                    "rule": key,
                    "label": labels[key],
                    "n_pairs_h1": h1_n,
                    "n_repos_h1": 8,
                    "n_pairs_h2": h2_n,
                    "n_repos_h2": 16,
                    "n_pairs_p24": p24_n,
                    "n_repos_p24": 24,
                    "h1_acc": st_m["h1_mean"],
                    "h2_acc": st_m["h2_mean"],
                    "p24_acc": st_m["p24_mean"],
                    "p24_ci_lo": st_m["p24_ci_lo"],
                    "p24_ci_hi": st_m["p24_ci_hi"],
                    "h1_ties": int((s[sub_w["cohort"] == "H1"] == 0.5).sum()),
                    "h2_ties": int((s[sub_w["cohort"] == "H2"] == 0.5).sum()),
                    "p24_ties": int((s == 0.5).sum()),
                    "delta_vs_locked": dl["delta"],
                    "ci_lo_vs_locked": dl["ci_lo"],
                    "ci_hi_vs_locked": dl["ci_hi"],
                    "repo_pos_vs_locked": dl["repo_pos"],
                    "repo_tie_vs_locked": dl["repo_tie"],
                    "repo_neg_vs_locked": dl["repo_neg"],
                    "delta_vs_c12m": np.nan,
                    "ci_lo_vs_c12m": np.nan,
                    "ci_hi_vs_c12m": np.nan,
                    "repo_pos_vs_c12m": np.nan,
                    "repo_tie_vs_c12m": np.nan,
                    "repo_neg_vs_c12m": np.nan,
                    "n_locked_ties": int(sub_tie.sum()),
                    "tie_wins": float(s[sub_tie].sum()),
                    "rem_ties": int((s[sub_tie] == 0.5).sum()),
                    "n_zero_ties": int(sub_tz.sum()),
                    "tie_wins_zero": float(s[sub_tz].sum()),
                    "rem_ties_zero": int((s[sub_tz] == 0.5).sum()),
                    "n_nonzero_ties": int(sub_tp.sum()),
                    "tie_wins_nonzero": float(s[sub_tp].sum()),
                    "rem_ties_nonzero": int((s[sub_tp] == 0.5).sum()),
                    "delta_vs_astra": da["delta"],
                    "ci_lo_vs_astra": da["ci_lo"],
                    "ci_hi_vs_astra": da["ci_hi"],
                    "repo_pos_vs_astra": da["repo_pos"],
                    "repo_tie_vs_astra": da["repo_tie"],
                    "repo_neg_vs_astra": da["repo_neg"],
                }
            )

    sum_df = pd.DataFrame(sum_rows)
    assert len(sum_df) == 28
    verify_pure_python(pairs_out, sum_df)
    sum_df.to_csv(ev / "history39_summary.csv", index=False)

    # 7. Emit compact publication-ready LaTeX table
    build_tex_table(sum_df, ev.parent / "generated/history39.tex")

    print("Verified 240 pairs (24 repos), builder diffs (0+34), same-def 12m diffs (10+9), coverage warnings (5+9 -> 226 clean pairs), and 39 locked ties (12 zero + 27 nonzero across 19 repos).")
    for mode in ("direct_full240", "direct_clean226", "tiebreak_full240", "tiebreak_clean226"):
        print(f"\n[{mode}]")
        sub = sum_df[sum_df["mode"] == mode]
        if mode.startswith("direct_"):
            for r in sub.itertuples(index=False):
                print(
                    f"  {r.rule:13s} | H1={r.h1_acc:.4f} H2={r.h2_acc:.4f} P24={r.p24_acc:.4f}[{r.p24_ci_lo:.4f},{r.p24_ci_hi:.4f}] (t={int(r.p24_ties):2d}) "
                    f"| vsLock={fmt_pp_ci(r.delta_vs_locked, r.ci_lo_vs_locked, r.ci_hi_vs_locked)} "
                    f"| vs12m={fmt_pp_ci(r.delta_vs_c12m, r.ci_lo_vs_c12m, r.ci_hi_vs_c12m)}"
                )
        else:
            for r in sub.itertuples(index=False):
                print(
                    f"  {r.rule:13s} | H1={r.h1_acc:.4f} H2={r.h2_acc:.4f} P24={r.p24_acc:.4f} "
                    f"| ties={r.tie_wins:4.1f}/{int(r.n_locked_ties)} (rem={int(r.rem_ties):2d}) "
                    f"[0/0={r.tie_wins_zero:4.1f}/{int(r.n_zero_ties)}, >0={r.tie_wins_nonzero:4.1f}/{int(r.n_nonzero_ties)}] "
                    f"| vsLock={fmt_pp_ci(r.delta_vs_locked, r.ci_lo_vs_locked, r.ci_hi_vs_locked)} "
                    f"| vsAstra={fmt_pp_ci(r.delta_vs_astra, r.ci_lo_vs_astra, r.ci_hi_vs_astra)}"
                )


if __name__ == "__main__":
    main()
