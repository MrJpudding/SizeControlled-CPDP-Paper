"""Post-hoc target-weighting sensitivity for the author-code HDP replay (v45).

Strictly offline and read-only over bundled v44 artifacts. Does not alter the
original 28 entries, author code, historical scores, or the 1,645 shared edges.
See native45_protocol.txt for the fixed post-hoc protocol.

Run from source/evidence/:
    python -X utf8 -B native45.py

Outputs:
    native45_summary.csv          -- 4 target-weighting regimes x 7 metrics (levels + gaps + interaction)
    native45_releases.csv         -- 75 per-release scores, gaps, interaction, and weighting contributions
    native45_parents.csv          -- 39 per-parent summaries and weighting contributions (prop descriptive only)
    native45_loo_parents.csv      -- 39 leave-one-parent-out sensitivities across parent/release/pair weights
    native45_fallback_strata.csv  -- common-target historical KS fallback vs non-fallback stratification (CSV only)
    ../generated/native44.tex     -- combined two-panel Table XV (Panel A verbatim from native44 + Panel B)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

BOOTSTRAP_REPS = 50000
BOOTSTRAP_SEED = 42
PROP_PARENT = "PROMISE/prop"
METRICS = [
    "single_adapted",
    "single_author",
    "ensemble_adapted",
    "ensemble_author",
    "single_gap",
    "ens_gap",
    "interaction",
]


def exact_doubled_midranks(x: np.ndarray) -> np.ndarray:
    """Return exact int64 doubled average midranks (ties preserved exactly)."""
    arr = np.asarray(x)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sx = arr[order]
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        # 1-based ranks span (i + 1) .. j; twice their mean is exact integer (i + 1) + j.
        out[order[i:j]] = (i + 1) + j
        i = j
    return out


def exact_pair_concordance(scores: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """Exact half-credit matched-pair concordance on int64 score vectors."""
    assert scores.dtype == np.int64
    su = scores[u]
    sv = scores[v]
    twice_wins = int(2 * np.sum(su > sv) + np.sum(su == sv))
    return twice_wins / (2.0 * len(u))


def pure_python_verify_target(
    author_ranks: list[np.ndarray],
    adapted_ranks: list[np.ndarray],
    u: np.ndarray,
    v: np.ndarray,
    s_auth: float,
    s_adap: float,
    e_auth: float,
    e_adap: float,
) -> None:
    """Independent pure-Python exact-integer check of single and ensemble C."""
    m = len(u)
    u_l = u.tolist()
    v_l = v.tolist()

    def py_c(vec: list[int]) -> float:
        tw = 0
        for ui, vi in zip(u_l, v_l):
            a_i = vec[ui]
            b_i = vec[vi]
            if a_i > b_i:
                tw += 2
            elif a_i == b_i:
                tw += 1
        return tw / (2.0 * m)

    k = len(author_ranks)
    py_s_auth = sum(py_c(r.tolist()) for r in author_ranks) / k
    py_s_adap = sum(py_c(r.tolist()) for r in adapted_ranks) / k

    n = len(author_ranks[0])
    sum_a = [0] * n
    sum_q = [0] * n
    for ra, rq in zip(author_ranks, adapted_ranks):
        ra_l = ra.tolist()
        rq_l = rq.tolist()
        for idx in range(n):
            sum_a[idx] += ra_l[idx]
            sum_q[idx] += rq_l[idx]
    py_e_auth = py_c(sum_a)
    py_e_adap = py_c(sum_q)

    assert abs(py_s_auth - s_auth) < 1e-15
    assert abs(py_s_adap - s_adap) < 1e-15
    assert abs(py_e_auth - e_auth) < 1e-15
    assert abs(py_e_adap - e_adap) < 1e-15


def ratio_bootstrap_regime(
    df_rel: pd.DataFrame,
    weight_col: str,
    ordered_parents: list[str],
    ix: np.ndarray,
    verify_multiplicity: bool = False,
) -> dict[str, tuple[float, float, float]]:
    """Compute point estimate and paired parent-cluster ratio-bootstrap 95% CI.

    For each parent cluster p in ordered_parents:
        D_p = sum_{t in p} w_t
        N_p(m) = sum_{t in p} w_t * y_{t, m}
    For each bootstrap replicate b with sampled parent indices ix[b]:
        est_b(m) = sum_{j=1..P} N_{ix[b, j]}(m) / sum_{j=1..P} D_{ix[b, j]}
    """
    sub = df_rel[df_rel["parent"].isin(ordered_parents)].copy()
    grp = sub.groupby("parent")
    denom = grp[weight_col].sum().reindex(ordered_parents).to_numpy(dtype=np.float64)
    assert np.all(denom > 0.0)
    denom_bs = denom[ix].sum(axis=1)

    results: dict[str, tuple[float, float, float]] = {}
    for metric in METRICS:
        num = (
            (sub[weight_col] * sub[metric])
            .groupby(sub["parent"])
            .sum()
            .reindex(ordered_parents)
            .to_numpy(dtype=np.float64)
        )
        est = float(num.sum() / denom.sum())
        bs = num[ix].sum(axis=1) / denom_bs

        if verify_multiplicity and metric == "interaction":
            # Explicit multiplicity check on the first 25 replicates
            p_count = len(ordered_parents)
            for b in range(25):
                mult = np.bincount(ix[b], minlength=p_count).astype(np.float64)
                est_m = float(np.dot(mult, num) / np.dot(mult, denom))
                assert abs(est_m - bs[b]) < 1e-15

        lo, hi = np.quantile(bs, [0.025, 0.975])
        results[metric] = (est, float(lo), float(hi))
    return results


def evaluate_edge_subset(
    d_sub: pd.DataFrame,
    pair_groups: dict[str, pd.DataFrame],
    z: np.lib.npyio.NpzFile,
    parent_map: dict[str, str],
    targets: list[str],
    run_pure_python_check: bool = False,
) -> pd.DataFrame:
    """Evaluate single-source and rank-ensemble C on a specified shared-edge subset."""
    rows: list[dict[str, object]] = []
    for t in targets:
        g = pair_groups[t]
        u = g["pos_row_idx"].to_numpy(dtype=np.int64)
        v = g["neg_row_idx"].to_numpy(dtype=np.int64)
        m_pairs = int(len(u))

        sub_t = d_sub[d_sub["target"] == t]
        assert len(sub_t) > 0, f"Zero shared edges for target {t}"

        author_ranks: list[np.ndarray] = []
        adapted_ranks: list[np.ndarray] = []
        single_a_vals: list[float] = []
        single_q_vals: list[float] = []

        for r in sub_t.itertuples(index=False):
            q = z[f"k{r.id}"].astype(np.int64)
            x = z[f"p{r.id}"]
            assert len(x) == len(q) and np.isfinite(x).all()
            a = exact_doubled_midranks(x)
            assert np.array_equal(a, (rankdata(x) * 2).astype(np.int64))
            assert np.array_equal(q, exact_doubled_midranks(q))

            author_ranks.append(a)
            adapted_ranks.append(q)
            single_a_vals.append(exact_pair_concordance(a, u, v))
            single_q_vals.append(exact_pair_concordance(q, u, v))

        s_auth = float(np.mean(single_a_vals))
        s_adap = float(np.mean(single_q_vals))
        sum_a = np.sum(author_ranks, axis=0, dtype=np.int64)
        sum_q = np.sum(adapted_ranks, axis=0, dtype=np.int64)
        e_auth = exact_pair_concordance(sum_a, u, v)
        e_adap = exact_pair_concordance(sum_q, u, v)

        if run_pure_python_check:
            pure_python_verify_target(
                author_ranks, adapted_ranks, u, v, s_auth, s_adap, e_auth, e_adap
            )

        s_gap = s_auth - s_adap
        e_gap = e_auth - e_adap
        inter = e_gap - s_gap

        rows.append(
            {
                "target": t,
                "parent": parent_map[t],
                "shared_sources": int(len(sub_t)),
                "n_pairs": m_pairs,
                "single_adapted": s_adap,
                "single_author": s_auth,
                "ensemble_adapted": e_adap,
                "ensemble_author": e_auth,
                "single_gap": s_gap,
                "ens_gap": e_gap,
                "interaction": inter,
            }
        )
    return pd.DataFrame(rows)


def build_combined_table_xv(ev: Path, summary_df: pd.DataFrame) -> None:
    """Rewrite ../generated/native44.tex as compact two-panel Table XV.

    Panel A preserves v44's exact four-stage 39-parent equal-weight results from
    native44_summary.csv. Panel B adds target-weighting sensitivity on the exact
    same 1,645-edge predictions.
    """
    n44_s = pd.read_csv(ev / "native44_summary.csv").set_index(["regime", "model", "metric"])

    def fmt_ci_pp(est: float, lo: float, hi: float) -> str:
        return f"${100.0 * est:+.2f}$ [${100.0 * lo:+.2f}$, ${100.0 * hi:+.2f}$]"

    def fmt_ci_n44(row: pd.Series) -> str:
        return fmt_ci_pp(float(row["estimate"]), float(row["lo"]), float(row["hi"]))

    s_idx = summary_df.set_index(["weighting", "metric"])

    def panel_b_cell(wkey: str, mkey: str) -> str:
        row = s_idx.loc[(wkey, mkey)]
        return fmt_ci_pp(float(row["estimate"]), float(row["ci_lo"]), float(row["ci_hi"]))

    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Author-code HDP versus adapted KS on the same 1,645 source--target edges: Panel~A reports four-stage concordances under equal parent weights; Panel~B reports target-weighting sensitivity of stage-$C$ implementation gaps (Author minus Adapted KS) and their interaction (Ensemble minus Single-source gap) on the exact same predictions.}\label{t:hdpcompare}",
        r"\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}\toprule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: Four-stage concordances across 39 target parents (equal release within parent, then equal across parents)}}\\ \midrule",
        r"Source aggregation & Implementation & $A$ & $E$ & $B$ & $C$ & $B-A$ (pp, 95\% CI) & $C-B$ (pp, 95\% CI)\\\midrule",
    ]
    for reg, label in [("single", "Mean of source scores"), ("ensemble", "Rank ensemble")]:
        for mod, name in [("adapted_shared", "Adapted KS"), ("author", "Author HDP")]:
            vals = [f"{float(n44_s.loc[(reg, mod, j), 'estimate']):.4f}" for j in "AEBC"]
            vals.extend(fmt_ci_n44(n44_s.loc[(reg, mod, j)]) for j in ["B-A", "C-B"])
            lines.append(" & ".join([label if mod == "adapted_shared" else "", name] + vals) + r"\\")
        if reg == "single":
            lines.append(r"\midrule")

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\emph{Panel B: Target-weighting sensitivity at stage $C$ on the same predictions (gaps in pp; paired parent-cluster ratio bootstrap 95\% CI)}}\\ \midrule",
            r"Target weighting & Parents / rels / pairs & \multicolumn{4}{r}{Single-source gap (pp, 95\% CI)} & Rank-ensemble gap (pp, 95\% CI) & Interaction (pp, 95\% CI)\\\midrule",
        ]
    )

    panel_b_rows = [
        ("parent_39p", "Equal parent (primary)", "39 / 75 / 15,428"),
        ("release_75r", "Equal release", "39 / 75 / 15,428"),
        ("pair_15428", "Equal pair", "39 / 75 / 15,428"),
        ("pair_no_prop_6964", r"Equal pair, excl.\ \emph{prop}$^{\dagger}$", "38 / 69 / 6,964"),
    ]
    for wkey, wlabel, support_str in panel_b_rows:
        g_s = panel_b_cell(wkey, "single_gap")
        g_e = panel_b_cell(wkey, "ens_gap")
        g_i = panel_b_cell(wkey, "interaction")
        lines.append(
            f"{wlabel} & {support_str} & \\multicolumn{{4}}{{r}}{{{g_s}}} & {g_e} & {g_i}\\\\"
        )

    lines.extend(
        [
            r"\bottomrule\end{tabular}",
            r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize Panel~A reproduces the four-stage 39-parent comparison: the first block averages matched concordances across available sources per target, and the second sums exact doubled module ranks before scoring (our rank-ensemble extension to the author code). Panel~B holds those exact predictions fixed and varies only target-side weighting. All Panel~B gaps are Author HDP minus Adapted KS at stage~$C$; Interaction equals rank-ensemble gap minus single-source gap. Every 95\% interval uses 50,000 paired target-parent cluster draws (seed~42, unadjusted), recomputing ratio numerators and denominators from sampled parent multiplicities for release and pair weights (38 parents when excluding \emph{prop}). $^{\dagger}$Post-hoc diagnostic excluding the six PROMISE/\emph{prop} tables (8,464 pairs, one parent); does not replace primary all-39-parent or all-15,428-pair analyses.\end{minipage}\end{table*}",
        ]
    )
    (ev.parent / "generated" / "native44.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    d = pd.read_csv(ev / "native44_index.csv")
    k = pd.read_csv(ev / "ks_edges42.csv")
    assert d[["source", "target"]].equals(k[["source", "target"]])
    assert len(d) == 2916 and np.array_equal(d["id"].to_numpy(), np.arange(2916))
    d["ks_fallback"] = k["ks_fallback"].to_numpy(dtype=np.int64)

    pm_json = json.loads(
        (ev / "inputs" / "p04" / "p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8")
    )["corrected_parent_mapping"]
    elig_p = pd.read_csv(ev / "eligibility.csv", index_col=0)["parent"].to_dict()
    assert pm_json == elig_p and len(pm_json) == 75 and len(set(pm_json.values())) == 39

    pairs = pd.read_csv(
        ev / "inputs" / "r" / "01_sealed_legacy_and_core" / "results_v15" / "stage1_matched_pairs_detail.csv"
    )
    assert len(pairs) == 15428
    pair_groups = {f"{f}/{p}": g for (f, p), g in pairs.groupby(["family", "project"], sort=True)}
    targets = sorted(pm_json.keys())
    assert sorted(pair_groups.keys()) == targets

    z = np.load(ev / "native44.npz")
    d_shared = d[d["nmatch"] > 0].copy()
    assert len(d_shared) == 1645
    assert all(f"p{rid}" in z for rid in d_shared["id"])
    assert all(f"p{rid}" not in z for rid in d[d["nmatch"] == 0]["id"])

    # 1. Exact doubled-rank scoring on all 75 targets (1,645 shared edges)
    rel_df = evaluate_edge_subset(
        d_shared, pair_groups, z, pm_json, targets, run_pure_python_check=True
    )
    assert len(rel_df) == 75 and int(rel_df["n_pairs"].sum()) == 15428

    # Cross-check exact parity with native44_releases.csv
    n44_rel = pd.read_csv(ev / "native44_releases.csv")
    for reg, mod, col in [
        ("single", "adapted_shared", "single_adapted"),
        ("single", "author", "single_author"),
        ("ensemble", "adapted_shared", "ensemble_adapted"),
        ("ensemble", "author", "ensemble_author"),
    ]:
        ref = (
            n44_rel[(n44_rel["regime"] == reg) & (n44_rel["model"] == mod)]
            .set_index("target")["C"]
            .reindex(rel_df["target"])
            .to_numpy(dtype=np.float64)
        )
        assert float(np.max(np.abs(rel_df[col].to_numpy() - ref))) < 1e-12, (reg, mod)

    # Add release-level target weights
    parent_rel_counts = rel_df.groupby("parent")["target"].transform("count")
    rel_df["parent_n_releases"] = parent_rel_counts.astype(np.int64)
    rel_df["pair_share"] = rel_df["n_pairs"] / float(rel_df["n_pairs"].sum())
    rel_df["w_parent"] = 1.0 / rel_df["parent_n_releases"]
    rel_df["w_release"] = 1.0
    rel_df["w_pair"] = rel_df["n_pairs"].astype(np.float64)

    # Exact additive contributions to global parent-, release-, and pair-weighted gaps
    tot_w_parent = float(rel_df["w_parent"].sum())
    tot_w_release = float(rel_df["w_release"].sum())
    tot_w_pair = float(rel_df["w_pair"].sum())
    assert abs(tot_w_parent - 39.0) < 1e-12 and abs(tot_w_release - 75.0) < 1e-12 and abs(tot_w_pair - 15428.0) < 1e-12

    for wname, wcol, tot_w in [
        ("parent", "w_parent", tot_w_parent),
        ("release", "w_release", tot_w_release),
        ("pair", "w_pair", tot_w_pair),
    ]:
        for m in ["single_gap", "ens_gap", "interaction"]:
            rel_df[f"contrib_{wname}_{m}"] = (rel_df[wcol] / tot_w) * rel_df[m]

    rel_df.to_csv(ev / "native45_releases.csv", index=False)

    # 2. Target-weighting summary with paired parent-cluster ratio bootstrap
    parents_39 = sorted(rel_df["parent"].unique().tolist())
    parents_38 = [p for p in parents_39 if p != PROP_PARENT]
    assert len(parents_39) == 39 and len(parents_38) == 38

    ix39 = np.random.default_rng(BOOTSTRAP_SEED).integers(39, size=(BOOTSTRAP_REPS, 39))
    ix38 = np.random.default_rng(BOOTSTRAP_SEED).integers(38, size=(BOOTSTRAP_REPS, 38))

    regime_specs = [
        ("parent_39p", "Equal parent (release-then-parent)", "w_parent", parents_39, ix39, 0),
        ("release_75r", "Equal release", "w_release", parents_39, ix39, 0),
        ("pair_15428", "Equal pair", "w_pair", parents_39, ix39, 0),
        ("pair_no_prop_6964", "Equal pair (excl. PROMISE/prop)", "w_pair", parents_38, ix38, 1),
    ]

    sum_rows: list[dict[str, object]] = []
    for wkey, wlabel, wcol, plist, ix_mat, is_diag in regime_specs:
        sub = rel_df[rel_df["parent"].isin(plist)]
        p_denoms = sub.groupby("parent")[wcol].sum().reindex(plist)
        max_p = str(p_denoms.idxmax())
        max_share = float(p_denoms.max() / p_denoms.sum())
        res = ratio_bootstrap_regime(sub, wcol, plist, ix_mat, verify_multiplicity=True)
        for m in METRICS:
            est, lo, hi = res[m]
            sum_rows.append(
                {
                    "weighting": wkey,
                    "label": wlabel,
                    "metric": m,
                    "n_parents": len(plist),
                    "n_releases": int(len(sub)),
                    "n_pairs": int(sub["n_pairs"].sum()),
                    "estimate": est,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "estimate_pp": 100.0 * est,
                    "ci_lo_pp": 100.0 * lo,
                    "ci_hi_pp": 100.0 * hi,
                    "ci_spans_zero": int(lo <= 0.0 <= hi),
                    "max_weight_parent": max_p,
                    "max_weight_share": max_share,
                    "is_posthoc_diagnostic": is_diag,
                }
            )
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(ev / "native45_summary.csv", index=False)

    # Verify exact parity with native44_summary.csv and native44_checks.csv on 39-parent equal weight
    n44_sum = pd.read_csv(ev / "native44_summary.csv").set_index(["regime", "model", "metric"])
    n44_chk = pd.read_csv(ev / "native44_checks.csv").set_index(["scope", "metric"])
    s39 = summary_df[summary_df["weighting"] == "parent_39p"].set_index("metric")

    for m_new, (reg, mod) in [
        ("single_adapted", ("single", "adapted_shared")),
        ("single_author", ("single", "author")),
        ("ensemble_adapted", ("ensemble", "adapted_shared")),
        ("ensemble_author", ("ensemble", "author")),
        ("single_gap", ("single", "author_minus_shared")),
        ("ens_gap", ("ensemble", "author_minus_shared")),
    ]:
        r44 = n44_sum.loc[(reg, mod, "C")]
        r45 = s39.loc[m_new]
        assert abs(float(r45["estimate"]) - float(r44["estimate"])) < 1e-12, m_new
        assert abs(float(r45["ci_lo"]) - float(r44["lo"])) < 1e-12, m_new
        assert abs(float(r45["ci_hi"]) - float(r44["hi"])) < 1e-12, m_new

    for m_new in ["single_gap", "ens_gap", "interaction"]:
        r44c = n44_chk.loc[("all", m_new)]
        r45 = s39.loc[m_new]
        assert abs(float(r45["estimate"]) - float(r44c["estimate"])) < 1e-12, m_new
        assert abs(float(r45["ci_lo"]) - float(r44c["lo"])) < 1e-12, m_new
        assert abs(float(r45["ci_hi"]) - float(r44c["hi"])) < 1e-12, m_new

    # Verify additive contributions sum exactly to global estimates
    s_idx = summary_df.set_index(["weighting", "metric"])
    for wkey, wname in [("parent_39p", "parent"), ("release_75r", "release"), ("pair_15428", "pair")]:
        for m in ["single_gap", "ens_gap", "interaction"]:
            assert abs(float(rel_df[f"contrib_{wname}_{m}"].sum()) - float(s_idx.loc[(wkey, m), "estimate"])) < 1e-14

    # 3. Per-parent contribution table (39 rows; PROMISE/prop explicitly marked descriptive only, no inference)
    n44_par = pd.read_csv(ev / "native44_parents.csv", index_col=0)
    par_rows: list[dict[str, object]] = []
    for p in parents_39:
        g = rel_df[rel_df["parent"] == p]
        n_rel = int(len(g))
        n_pr = int(g["n_pairs"].sum())
        row: dict[str, object] = {
            "parent": p,
            "n_releases": n_rel,
            "n_pairs": n_pr,
            "release_share": n_rel / 75.0,
            "pair_share": n_pr / 15428.0,
        }
        for m in METRICS:
            row[f"parent_mean_{m}"] = float(g[m].mean())
            row[f"pair_w_{m}"] = float((g["n_pairs"] * g[m]).sum() / n_pr)
        for wname in ["parent", "release", "pair"]:
            for m in ["single_gap", "ens_gap", "interaction"]:
                row[f"contrib_{wname}_{m}"] = float(g[f"contrib_{wname}_{m}"].sum())
        row["inference_note"] = (
            "single_parent_descriptive_only_no_inference"
            if p == PROP_PARENT
            else "single_parent_cluster"
        )
        par_rows.append(row)

        # Cross-check against native44_parents.csv
        assert abs(row["parent_mean_single_gap"] - float(n44_par.loc[p, "single_gap"])) < 1e-12
        assert abs(row["parent_mean_ens_gap"] - float(n44_par.loc[p, "ens_gap"])) < 1e-12
        assert abs(row["parent_mean_interaction"] - float(n44_par.loc[p, "interaction"])) < 1e-12
        assert n_pr == int(n44_par.loc[p, "n"])

    par_df = pd.DataFrame(par_rows)
    par_df.to_csv(ev / "native45_parents.csv", index=False)

    # 4. Leave-one-parent-out table (39 rows)
    loo_rows: list[dict[str, object]] = []
    full_vals = {
        (wname, m): float(s_idx.loc[(wkey, m), "estimate"])
        for wkey, wname in [("parent_39p", "parent"), ("release_75r", "release"), ("pair_15428", "pair")]
        for m in ["single_gap", "ens_gap", "interaction"]
    }
    for p in parents_39:
        omitted = rel_df[rel_df["parent"] == p]
        rem = rel_df[rel_df["parent"] != p]
        lrow: dict[str, object] = {
            "omitted_parent": p,
            "omitted_releases": int(len(omitted)),
            "omitted_pairs": int(omitted["n_pairs"].sum()),
            "rem_parents": 38,
            "rem_releases": int(len(rem)),
            "rem_pairs": int(rem["n_pairs"].sum()),
        }
        for wname, wcol in [("parent", "w_parent"), ("release", "w_release"), ("pair", "w_pair")]:
            denom_rem = float(rem[wcol].sum())
            for m in ["single_gap", "ens_gap", "interaction"]:
                val = float((rem[wcol] * rem[m]).sum() / denom_rem)
                lrow[f"{wname}_{m}"] = val
                lrow[f"delta_{wname}_{m}"] = val - full_vals[(wname, m)]
        loo_rows.append(lrow)

    loo_df = pd.DataFrame(loo_rows)
    loo_df.to_csv(ev / "native45_loo_parents.csv", index=False)

    # Cross-check LOO min/max for equal-parent against native44_checks.csv and prop-excluded pair estimate
    for m in ["single_gap", "ens_gap", "interaction"]:
        r44c = n44_chk.loc[("all", m)]
        assert abs(float(loo_df[f"parent_{m}"].min()) - float(r44c["loo_min"])) < 1e-12
        assert abs(float(loo_df[f"parent_{m}"].max()) - float(r44c["loo_max"])) < 1e-12
        prop_loo = loo_df[loo_df["omitted_parent"] == PROP_PARENT].iloc[0]
        assert abs(float(prop_loo[f"pair_{m}"]) - float(s_idx.loc[("pair_no_prop_6964", m), "estimate"])) < 1e-12

    # 5. Common-target historical KS fallback vs non-fallback stratification (reproduction CSV only)
    fb_counts = d_shared.groupby(["target", "ks_fallback"]).size().unstack(fill_value=0)
    common_targets = sorted(fb_counts[(fb_counts[0] > 0) & (fb_counts[1] > 0)].index.tolist())
    excluded_targets = sorted(set(targets) - set(common_targets))
    common_parents = sorted({pm_json[t] for t in common_targets})
    common_parents_no_prop = [p for p in common_parents if p != PROP_PARENT]

    ix_c = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(common_parents), size=(BOOTSTRAP_REPS, len(common_parents))
    )
    ix_c_np = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(common_parents_no_prop), size=(BOOTSTRAP_REPS, len(common_parents_no_prop))
    )

    strata_specs = [
        ("all_shared_common", d_shared[d_shared["target"].isin(common_targets)]),
        ("non_fallback_common", d_shared[(d_shared["target"].isin(common_targets)) & (d_shared["ks_fallback"] == 0)]),
        ("fallback_common", d_shared[(d_shared["target"].isin(common_targets)) & (d_shared["ks_fallback"] == 1)]),
    ]
    strata_rows: list[dict[str, object]] = []
    for sname, d_stratum in strata_specs:
        s_rel = evaluate_edge_subset(
            d_stratum, pair_groups, z, pm_json, common_targets, run_pure_python_check=False
        )
        s_rel["w_parent"] = 1.0 / s_rel.groupby("parent")["target"].transform("count")
        s_rel["w_release"] = 1.0
        s_rel["w_pair"] = s_rel["n_pairs"].astype(np.float64)

        w_specs = [
            ("parent_common", "w_parent", common_parents, ix_c, 0),
            ("release_common", "w_release", common_parents, ix_c, 0),
            ("pair_common", "w_pair", common_parents, ix_c, 0),
            ("pair_no_prop_common", "w_pair", common_parents_no_prop, ix_c_np, 1),
        ]
        for wkey, wcol, plist, ix_mat, is_diag in w_specs:
            sub = s_rel[s_rel["parent"].isin(plist)]
            res = ratio_bootstrap_regime(sub, wcol, plist, ix_mat, verify_multiplicity=False)
            n_edges_scope = int(d_stratum[d_stratum["target"].isin(sub["target"])].shape[0])
            min_src_scope = int(sub["shared_sources"].min())
            for m in METRICS:
                est, lo, hi = res[m]
                strata_rows.append(
                    {
                        "stratum": sname,
                        "weighting": wkey,
                        "metric": m,
                        "n_edges": n_edges_scope,
                        "min_sources_per_target": min_src_scope,
                        "n_parents": len(plist),
                        "n_releases": int(len(sub)),
                        "n_pairs": int(sub["n_pairs"].sum()),
                        "excluded_targets": ";".join(excluded_targets),
                        "estimate": est,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "estimate_pp": 100.0 * est,
                        "ci_lo_pp": 100.0 * lo,
                        "ci_hi_pp": 100.0 * hi,
                        "ci_spans_zero": int(lo <= 0.0 <= hi),
                        "is_posthoc_diagnostic": is_diag,
                        "note": "descriptive_stratification_only_not_causal_effect",
                    }
                )

    strata_df = pd.DataFrame(strata_rows)
    strata_df.to_csv(ev / "native45_fallback_strata.csv", index=False)

    # 6. Build combined two-panel Table XV in ../generated/native44.tex
    build_combined_table_xv(ev, summary_df)

    # Concise stdout summary
    disp = summary_df[summary_df["metric"].isin(["single_gap", "ens_gap", "interaction"])][
        ["weighting", "metric", "n_parents", "n_releases", "n_pairs", "estimate_pp", "ci_lo_pp", "ci_hi_pp", "ci_spans_zero"]
    ]
    print(disp.to_string(index=False))
    print(
        f"Common fallback/non-fallback target support: {len(common_targets)}/75 targets, "
        f"{len(common_parents)}/39 parents, excluded={excluded_targets}"
    )
    print(
        strata_df[
            (strata_df["metric"].isin(["single_gap", "ens_gap", "interaction"]))
            & (strata_df["weighting"].isin(["parent_common", "pair_common"]))
        ][["stratum", "weighting", "metric", "n_edges", "estimate_pp", "ci_lo_pp", "ci_hi_pp"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
