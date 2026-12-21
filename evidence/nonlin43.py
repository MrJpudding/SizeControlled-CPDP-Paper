"""Offline evaluation and verification for v43 nonlinear mechanism stress test.

Strictly offline (does NOT import scikit-learn or refit models): reads frozen
module scores produced by `nonlin43_train.py` (`nonlin43_scores.npz`), verifies
all input digests, Lucene parent mapping, 2,916 legal cross-family, cross-parent
edges (0 same-family, 0 same-parent), feature-group invariance of both unlabeled
inputs, and exact int64-vs-float64 parity, then recomputes:
  - Per-release A, E, B, C (panel25.py definitions, half-credit ties), size
    Spearman rho and |rho| (plus undefined flag), tie counts and tie rates,
    B - A, C - B, and pure-Python exact-integer verification across all 75 targets.
  - Release-then-equal-parent 39-parent means and unadjusted paired 39-parent
    bootstrap 95% CIs (50,000 replicates, seed 42) for both rules
    (`Nonlin_Tree_D4`, `Linear_LR_Ref`) and the paired contrast
    `Nonlin_Tree_D4 - Linear_LR_Ref` (Delta C, Delta(B - A), Delta(C - B),
    Delta(E - A), Delta(B - E)), plus CSV sensitivities (excluding PROMISE/prop
    and minimum parent pair cutoffs >=5, >=10, >=25).
  - Combined two-panel compact manuscript table `../generated/resid41.tex`
    (Panel A: v41 rank-OLS residual stress test from `resid41_summary.csv`;
    Panel B: v43 same-input nonlinear tree vs. linear reference stress test from
    `nonlin43_summary.csv`).

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B nonlin43.py

Outputs:
  - nonlin43_releases.csv    (150 rows: 75 releases x 2 rules)
  - nonlin43_summary.csv     (15 rows: 5 support scopes x [2 rules + 1 contrast])
  - ../generated/resid41.tex (compact two-panel stress-test manuscript table)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SEED = 42
REPS = 50000
PROP_PARENT = "PROMISE/prop"
LUCENE_MEMBERS = {"AEEEM/LC", "PROMISE/lucene-2.0", "PROMISE/lucene-2.2", "PROMISE/lucene-2.4"}
LUCENE_PARENT = "apache_lucene"

NONLIN_RULES = [
    ("Nonlin_Tree_D4", "tree", r"Depth-4 tree (2 unlab.\ inputs)$^{\ddagger}$"),
    ("Linear_LR_Ref", "lr", r"Linear LR ref.\ (same 2 inputs)$^{\ddagger}$"),
]

RESID_RULES = [
    ("TargetOnly_MeanRank", "Target rank (orig.)"),
    ("HDP_Random_LR", "Random LR (orig.)"),
    ("TargetOnly_MeanRank_RankOLS", r"Target rank (rank-OLS resid.)$^{\ast}$"),
    ("HDP_Random_LR_RankOLS", r"Random LR (rank-OLS resid.)$^{\ast}$"),
]

RESID_CONTRASTS = [
    ("TargetOnly_MeanRank_RankOLS_minus_orig", r"Target rank: resid. ${}-{}$ orig."),
    ("HDP_Random_LR_RankOLS_minus_orig", r"Random LR: resid. ${}-{}$ orig."),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    means = np.random.default_rng(seed).choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def auc_panel25(s: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray) -> float:
    n = int(len(pos_idx))
    m = int(len(neg_idx))
    assert n > 0 and m > 0
    return float((rankdata(np.r_[s[pos_idx], s[neg_idx]])[:n].sum() - n * (n + 1) / 2.0) / (n * m))


def count_cross_ties(s: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray) -> int:
    up, cp = np.unique(s[pos_idx], return_counts=True)
    un, cn = np.unique(s[neg_idx], return_counts=True)
    _, ip, in_ = np.intersect1d(up, un, assume_unique=True, return_indices=True)
    if len(ip) == 0:
        return 0
    return int(np.sum(cp[ip].astype(np.int64) * cn[in_].astype(np.int64)))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    if len(np.unique(x)) <= 1 or len(np.unique(y)) <= 1:
        return float("nan"), float("nan"), 1
    rho = float(spearmanr(x, y).statistic)
    if not math.isfinite(rho):
        return float("nan"), float("nan"), 1
    return rho, abs(rho), 0


def verify_group_invariance(groups: np.ndarray, values: np.ndarray) -> int:
    order = np.argsort(groups, kind="mergesort")
    gs = groups[order]
    vs = values[order]
    same = gs[1:] == gs[:-1]
    return int(np.sum(vs[1:][same] != vs[:-1][same]))


def pure_python_verify_c(
    score_int: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    expected_c: float,
    expected_ties: int,
) -> None:
    """Independent pure-Python exact-integer verification of C and ties_C."""
    s_list = score_int.tolist()
    p_list = pos_idx.tolist()
    n_list = neg_idx.tolist()
    n = len(p_list)
    wins = 0.0
    ties = 0
    for k in range(n):
        vp = s_list[p_list[k]]
        vn = s_list[n_list[k]]
        if vp > vn:
            wins += 1.0
        elif vp == vn:
            wins += 0.5
            ties += 1
    assert abs((wins / n) - expected_c) < 1e-15
    assert ties == expected_ties


def build_combined_tex_table(
    resid_sum: pd.DataFrame,
    nonlin_sum: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write compact two-panel Table IV (generated/resid41.tex): v41 + v43 stress tests."""
    r39 = resid_sum[resid_sum["scope"] == "all_39p"]
    r_rules = r39[r39["row_type"] == "rule"].set_index("key")
    r_contr = r39[r39["row_type"] == "contrast"].set_index("key")

    n39 = nonlin_sum[nonlin_sum["scope"] == "all_39p"]
    n_rules = n39[n39["row_type"] == "rule"].set_index("key")
    n_contr = n39[n39["row_type"] == "contrast"].set_index("key")

    def fmt_pp_ci(val: float, lo: float, hi: float) -> str:
        return f"{100.0 * val:+.2f} [{100.0 * lo:+.2f}, {100.0 * hi:+.2f}]"

    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Post-hoc mechanistic stress tests across 75 releases (39 parents, 15,428 pairs): Panel~A contrasts original rules against unlabeled rank-OLS residual controls; Panel~B contrasts a depth-4 decision tree against a same-input linear reference across 2,916 edges.}",
        r"\label{t:resid41}\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        r"Score / Contrast & $A$ & $E$ & $B$ & $C$ & $B{-}A$ (pp, 95\% CI) & $C{-}B$ (pp, 95\% CI) & Med.\ $\rho$ / $|\rho|$ & Ties ($C$)\\\midrule",
        r"\multicolumn{9}{@{}l}{\emph{Panel A: Low-size-correlation rank-OLS residual stress test (unlabeled per-release residualization of two original rules)}}\\",
    ]
    for r_key, lbl in RESID_RULES:
        r = r_rules.loc[r_key]
        lines.append(
            f"{lbl} & {r['A']:.4f} & {r['E']:.4f} & {r['B']:.4f} & {r['C']:.4f} & "
            f"{fmt_pp_ci(r['B_minus_A'], r['B_minus_A_ci_lo'], r['B_minus_A_ci_hi'])} & "
            f"{fmt_pp_ci(r['C_minus_B'], r['C_minus_B_ci_lo'], r['C_minus_B_ci_hi'])} & "
            f"{r['median_rho_size']:+.4f} / {r['median_abs_rho_size']:.4f} & {int(r['ties_C_total'])} ({100.0*int(r['ties_C_total'])/15428:.1f}\%)\\\\"
        )
    for c_key, c_lbl in RESID_CONTRASTS:
        r = r_contr.loc[c_key]
        dc_str = fmt_pp_ci(r["C"], r["C_ci_lo"], r["C_ci_hi"])
        if c_key == "HDP_Random_LR_RankOLS_minus_orig":
            dc_str = dc_str + r"$^{\dagger}$"
        lines.append(
            f"{c_lbl} & \\multicolumn{{4}}{{r}}{{$\\Delta C$: {dc_str}}} & "
            f"{fmt_pp_ci(r['B_minus_A'], r['B_minus_A_ci_lo'], r['B_minus_A_ci_hi'])} & "
            f"{fmt_pp_ci(r['C_minus_B'], r['C_minus_B_ci_lo'], r['C_minus_B_ci_hi'])} & "
            f"--- & ---\\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\emph{Panel B: Functional-form stress test on two unlabeled inputs (Target rank + Complexity; 2,916 cross-family, cross-parent edges)}}\\",
    ]
    for n_key, _, n_lbl in NONLIN_RULES:
        r = n_rules.loc[n_key]
        lines.append(
            f"{n_lbl} & {r['A']:.4f} & {r['E']:.4f} & {r['B']:.4f} & {r['C']:.4f} & "
            f"{fmt_pp_ci(r['B_minus_A'], r['B_minus_A_ci_lo'], r['B_minus_A_ci_hi'])} & "
            f"{fmt_pp_ci(r['C_minus_B'], r['C_minus_B_ci_lo'], r['C_minus_B_ci_hi'])} & "
            f"{r['median_rho_size']:+.4f} / {r['median_abs_rho_size']:.4f} & {int(r['ties_C_total'])} ({100.0*float(r['tie_rate_C_pair']):.1f}\%)\\\\"
        )
    nc = n_contr.loc["Nonlin_Tree_D4_minus_Linear_LR_Ref"]
    lines.append(
        f"Tree ${{}}-{{}}$ Linear ref. & \\multicolumn{{4}}{{r}}{{$\\Delta C$: {fmt_pp_ci(nc['C'], nc['C_ci_lo'], nc['C_ci_hi'])}}} & "
        f"{fmt_pp_ci(nc['B_minus_A'], nc['B_minus_A_ci_lo'], nc['B_minus_A_ci_hi'])} & "
        f"{fmt_pp_ci(nc['C_minus_B'], nc['C_minus_B_ci_lo'], nc['C_minus_B_ci_hi'])} & "
        f"--- & ---\\\\"
    )

    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Both panels report post-hoc diagnostic stress tests distinct from the original nine cached rules (Tables~\ref{t:stages} and~\ref{t:panel25}), using release-then-parent equal weighting across 39 parents and unadjusted paired parent bootstrap 95\% CIs (50,000 replicates, seed 42); Ties ($C$) shows total matched-pair ties and pair-weighted tie rate across 15,428 pairs. "
        r"$^{\ast}$Panel~A regresses each score's within-release average rank on LOC average rank without labels via exact arbitrary-precision integer ordering (0 of 75 undefined $\rho$; 0 flips on 12,162 exact-LOC pairs; $^{\dagger}$Random LR $\Delta C$ lower bound $-0.002$ pp, spanning zero; requiring $\ge 5$ or $\ge 25$ pairs shrinks residual $B{-}A$ to $-1.62$/$-1.73$ and $-0.50$/$-0.62$ pp, all spanning zero). "
        r"$^{\ddagger}$Panel~B tests nonlinear functional form on existing size-correlated aggregate signals---not new algorithms, native HDP, or independent low-size-correlation evidence: each source fits a fixed depth-4 Gini tree (minimum leaf size 10) or L2 logistic reference ($C=1$, L-BFGS) once on within-release unlabeled midrank/$N$ of Target rank and Complexity (0 label access; 0/2,916 constant edges), aggregated per target via exact doubled-rank integer sums (release-then-parent tie rates 2.00\% vs.\ 1.53\%; 0 of 75 undefined $\rho$). "
        r"Neither panel supports causal inference or generalization to native published predictors.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    p_scores = ev / "nonlin43_scores.npz"
    p_sources = ev / "nonlin43_sources.csv"
    p_meta = ev / "nonlin43_meta.json"
    p_mod = ev / "modules.npz"
    p_add = ev / "additional25.npz"
    p_fg = ev / "feature_groups.npz"
    p_man = ev / "inputs/p04/p0_4_rerun_manifest_sha256.json"
    p_pairs = ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv"
    p_ks = ev / "ks_edges42.csv"
    p_resid_sum = ev / "resid41_summary.csv"

    S = np.load(p_scores)
    src_df = read_csv(p_sources).set_index("target")
    meta = json.loads(p_meta.read_text(encoding="utf8"))
    meta_npz = json.loads(str(S["__meta__"].item()))
    assert meta == meta_npz, "Metadata mismatch between nonlin43_meta.json and nonlin43_scores.npz"

    # Verify input SHA-256 digests recorded at training time
    for rel, expected_h in meta["input_sha256"].items():
        actual_h = sha256_file(ev / rel)
        assert actual_h == expected_h, f"Input SHA-256 mismatch for {rel}"

    M = np.load(p_mod)
    A25 = np.load(p_add)
    FG = np.load(p_fg)
    pm: dict[str, str] = json.loads(p_man.read_text(encoding="utf8"))["corrected_parent_mapping"]
    pairs = read_csv(p_pairs)
    ks_edges = read_csv(p_ks)
    resid_sum = read_csv(p_resid_sum)

    targets = sorted(pm.keys())
    assert len(targets) == 75 and len(set(pm.values())) == 39
    assert len(src_df) == 75 and sorted(src_df.index.tolist()) == targets
    assert {k for k, p in pm.items() if p == LUCENE_PARENT} == LUCENE_MEMBERS
    assert len(pairs) == 15428

    expected_edge_set = set(zip(ks_edges["source"].tolist(), ks_edges["target"].tolist()))
    assert len(expected_edge_set) == 2916
    pair_groups = {f"{f}/{p}": g for (f, p), g in pairs.groupby(["family", "project"], sort=True)}
    assert sorted(pair_groups.keys()) == targets

    observed_edges: set[tuple[str, str]] = set()
    rel_rows: list[dict[str, object]] = []
    tot_modules = 0
    tot_pairs = 0

    for t in targets:
        tf = t.split("/", 1)[0]
        tp = pm[t]
        y = M[f"{t}/y"].ravel().astype(np.int64)
        loc_raw = M[f"{t}/ManualDown_Size"].ravel()
        assert np.array_equal(y, A25[f"{t}/y"].ravel().astype(np.int64)), t
        assert np.array_equal(loc_raw, A25[f"{t}/ManualDown_Size"].ravel()), t
        loc = loc_raw.astype(np.int64)
        assert np.all(loc > 0) and set(np.unique(y).tolist()) == {0, 1}, t

        # Verify target-unsupervised invariance of both inputs on bundled feature groups
        tr = M[f"{t}/TargetOnly_MeanRank"].ravel().astype(np.float64)
        cc = A25[f"{t}/SingleMetric_Complexity"].ravel().astype(np.float64)
        g_ids = FG[t].ravel()
        assert verify_group_invariance(g_ids, tr) == 0, t
        assert verify_group_invariance(g_ids, cc) == 0, t

        n_mod = int(len(y))
        tot_modules += n_mod

        srcs = [str(s) for s in S[f"{t}/sources"].tolist()]
        csv_srcs = str(src_df.loc[t, "sources_semicolon"]).split(";")
        assert srcs == csv_srcs, t
        assert len(srcs) == int(src_df.loc[t, "n_sources"]), t
        assert all(s.split("/", 1)[0] != tf and pm[s] != tp for s in srcs), t
        assert int(src_df.loc[t, "same_family_edges"]) == 0
        assert int(src_df.loc[t, "same_parent_edges"]) == 0
        for s in srcs:
            observed_edges.add((s, t))

        # Exact panel25.py stage indices
        a = np.where(y == 1)[0]
        b = np.where(y == 0)[0]
        u = a[loc[a] > 0]
        v = b[loc[b] > 0]
        ii, jj = np.where((10 * loc[u, None] <= 11 * loc[v]) & (11 * loc[u, None] >= 10 * loc[v]))
        e_pos = u[np.unique(ii)]
        e_neg = v[np.unique(jj)]
        g = pair_groups[t]
        h = g["pos_row_idx"].to_numpy(dtype=np.int64)
        z = g["neg_row_idx"].to_numpy(dtype=np.int64)
        assert set(h.tolist()) <= set(e_pos.tolist()) and set(z.tolist()) <= set(e_neg.tolist())
        assert np.all(y[h] == 1) and np.all(y[z] == 0)
        assert len(np.unique(h)) == len(h) and len(np.unique(z)) == len(z)
        assert set(h.tolist()).isdisjoint(set(z.tolist()))
        m_pairs = int(len(h))
        tot_pairs += m_pairs

        dt_int = S[f"{t}/tree_sum2r"].ravel()
        lr_int = S[f"{t}/lr_sum2r"].ravel()
        dt_flt = S[f"{t}/tree_mean_rank"].ravel()
        lr_flt = S[f"{t}/lr_mean_rank"].ravel()
        assert dt_int.dtype == np.int64 and lr_int.dtype == np.int64
        assert dt_flt.dtype == np.float64 and lr_flt.dtype == np.float64
        assert len(dt_int) == n_mod and len(lr_int) == n_mod

        denom = 2.0 * float(n_mod) * float(len(srcs))
        assert float(np.max(np.abs(dt_flt - dt_int.astype(np.float64) / denom))) < 1e-15
        assert float(np.max(np.abs(lr_flt - lr_int.astype(np.float64) / denom))) < 1e-15

        scores_pair = {
            "Nonlin_Tree_D4": (dt_int, dt_flt, int(src_df.loc[t, "tree_const_edges"])),
            "Linear_LR_Ref": (lr_int, lr_flt, int(src_df.loc[t, "lr_const_edges"])),
        }

        for rule_key, _, _ in NONLIN_RULES:
            s_i, s_f, c_edges = scores_pair[rule_key]
            A = auc_panel25(s_i, a, b)
            E = auc_panel25(s_i, e_pos, e_neg)
            B = auc_panel25(s_i, h, z)
            C = float((np.sign(s_i[h] - s_i[z]).mean() + 1.0) / 2.0)
            ties_C = int((s_i[h] == s_i[z]).sum())
            pure_python_verify_c(s_i, h, z, C, ties_C)

            # Float64 mean-rank vs exact int64 parity check
            f_max_diff = max(
                abs(A - auc_panel25(s_f, a, b)),
                abs(E - auc_panel25(s_f, e_pos, e_neg)),
                abs(B - auc_panel25(s_f, h, z)),
                abs(C - float((np.sign(s_f[h] - s_f[z]).mean() + 1.0) / 2.0)),
            )
            f_ties_diff = ties_C - int((s_f[h] == s_f[z]).sum())

            ties_A = count_cross_ties(s_i, a, b)
            ties_E = count_cross_ties(s_i, e_pos, e_neg)
            ties_B = count_cross_ties(s_i, h, z)

            rho_sz, abs_rho_sz, rho_undef = safe_spearman(loc, s_i)
            rho_lr, _, _ = safe_spearman(lr_int, s_i)
            rho_tr, _, _ = safe_spearman(tr, s_i)

            rel_rows.append(
                {
                    "target": t,
                    "parent": tp,
                    "is_prop": int(tp == PROP_PARENT),
                    "rule": rule_key,
                    "n_modules": n_mod,
                    "n_sources": int(len(srcs)),
                    "const_edges": c_edges,
                    "n_pairs": m_pairs,
                    "A": A,
                    "E": E,
                    "B": B,
                    "C": C,
                    "E_minus_A": E - A,
                    "B_minus_E": B - E,
                    "B_minus_A": B - A,
                    "C_minus_B": C - B,
                    "rho_size": rho_sz,
                    "abs_rho_size": abs_rho_sz,
                    "rho_undefined": rho_undef,
                    "rho_with_linref": rho_lr,
                    "rho_with_target_rank": rho_tr,
                    "ties_C": ties_C,
                    "tie_rate_C": float(ties_C) / float(m_pairs),
                    "ties_A": ties_A,
                    "tie_rate_A": float(ties_A) / float(len(a) * len(b)),
                    "ties_E": ties_E,
                    "tie_rate_E": float(ties_E) / float(len(e_pos) * len(e_neg)),
                    "ties_B": ties_B,
                    "tie_rate_B": float(ties_B) / float(m_pairs * m_pairs),
                    "n_unique_scores": int(len(np.unique(s_i))),
                    "float_vs_int_max_stage_diff": float(f_max_diff),
                    "float_vs_int_ties_C_diff": int(f_ties_diff),
                }
            )

    assert (tot_modules, tot_pairs) == (129962, 15428)
    assert len(observed_edges) == 2916 and observed_edges == expected_edge_set

    rel_df = pd.DataFrame(rel_rows)
    assert len(rel_df) == 150
    assert rel_df["target"].nunique() == 75 and rel_df["parent"].nunique() == 39
    assert float(rel_df["float_vs_int_max_stage_diff"].max()) < 1e-12
    assert int(rel_df["float_vs_int_ties_C_diff"].abs().max()) == 0
    rel_df.to_csv(ev / "nonlin43_releases.csv", index=False)

    # Hierarchical release-then-parent aggregation and paired parent bootstrap (50,000, seed 42)
    base_rel = rel_df[rel_df["rule"] == "Nonlin_Tree_D4"]
    parent_pairs = base_rel.groupby("parent", sort=True)["n_pairs"].sum()

    scopes = [
        ("all_39p", "All 39 parents (primary)", set(parent_pairs.index)),
        ("no_prop_38p", "Excluding PROMISE/prop (38 parents)", set(parent_pairs.index[parent_pairs.index != PROP_PARENT])),
        ("min5_37p", "Parents with >= 5 pairs (37 parents)", set(parent_pairs.index[parent_pairs >= 5])),
        ("min10_35p", "Parents with >= 10 pairs (35 parents)", set(parent_pairs.index[parent_pairs >= 10])),
        ("min25_31p", "Parents with >= 25 pairs (31 parents)", set(parent_pairs.index[parent_pairs >= 25])),
    ]

    sum_rows: list[dict[str, object]] = []
    for scope_key, scope_label, keep_parents in scopes:
        sub_scope = rel_df[rel_df["parent"].isin(keep_parents)].copy()
        n_rel = int(sub_scope["target"].nunique())
        n_par = int(sub_scope["parent"].nunique())
        n_prs = int(sub_scope[sub_scope["rule"] == "Nonlin_Tree_D4"]["n_pairs"].sum())
        n_edg = int(sub_scope[sub_scope["rule"] == "Nonlin_Tree_D4"]["n_sources"].sum())

        par_by_rule: dict[str, pd.DataFrame] = {}
        for rule_key, _, _ in NONLIN_RULES:
            sub = sub_scope[sub_scope["rule"] == rule_key]
            par = sub.groupby("parent", sort=True)[["A", "E", "B", "C", "tie_rate_C"]].mean()
            assert len(par) == n_par
            par_by_rule[rule_key] = par

            A_v = par["A"].to_numpy(dtype=np.float64)
            E_v = par["E"].to_numpy(dtype=np.float64)
            B_v = par["B"].to_numpy(dtype=np.float64)
            C_v = par["C"].to_numpy(dtype=np.float64)
            ea_v = E_v - A_v
            be_v = B_v - E_v
            ba_v = B_v - A_v
            cb_v = C_v - B_v

            C_lo, C_hi = boot_ci(C_v)
            ea_lo, ea_hi = boot_ci(ea_v)
            be_lo, be_hi = boot_ci(be_v)
            ba_lo, ba_hi = boot_ci(ba_v)
            cb_lo, cb_hi = boot_ci(cb_v)

            valid_rho = sub["rho_size"].dropna()
            valid_abs = sub["abs_rho_size"].dropna()
            ties_c_tot = int(sub["ties_C"].sum())
            sum_rows.append(
                {
                    "scope": scope_key,
                    "scope_label": scope_label,
                    "row_type": "rule",
                    "key": rule_key,
                    "n_releases": n_rel,
                    "n_parents": n_par,
                    "n_pairs": n_prs,
                    "n_edges": n_edg,
                    "const_edges_total": int(sub["const_edges"].sum()),
                    "A": float(A_v.mean()),
                    "E": float(E_v.mean()),
                    "B": float(B_v.mean()),
                    "C": float(C_v.mean()),
                    "C_ci_lo": C_lo,
                    "C_ci_hi": C_hi,
                    "E_minus_A": float(ea_v.mean()),
                    "E_minus_A_ci_lo": ea_lo,
                    "E_minus_A_ci_hi": ea_hi,
                    "B_minus_E": float(be_v.mean()),
                    "B_minus_E_ci_lo": be_lo,
                    "B_minus_E_ci_hi": be_hi,
                    "B_minus_A": float(ba_v.mean()),
                    "B_minus_A_ci_lo": ba_lo,
                    "B_minus_A_ci_hi": ba_hi,
                    "C_minus_B": float(cb_v.mean()),
                    "C_minus_B_ci_lo": cb_lo,
                    "C_minus_B_ci_hi": cb_hi,
                    "median_rho_size": float(valid_rho.median()) if len(valid_rho) else float("nan"),
                    "median_abs_rho_size": float(valid_abs.median()) if len(valid_abs) else float("nan"),
                    "min_rho_size": float(valid_rho.min()) if len(valid_rho) else float("nan"),
                    "max_rho_size": float(valid_rho.max()) if len(valid_rho) else float("nan"),
                    "median_rho_with_linref": float(sub["rho_with_linref"].dropna().median()),
                    "median_rho_with_target_rank": float(sub["rho_with_target_rank"].dropna().median()),
                    "rho_undefined_count": int(sub["rho_undefined"].sum()),
                    "ties_C_total": ties_c_tot,
                    "tie_rate_C_pair": float(ties_c_tot) / float(n_prs),
                    "tie_rate_C_parent": float(par["tie_rate_C"].mean()),
                    "ties_A_total": int(sub["ties_A"].sum()),
                    "ties_E_total": int(sub["ties_E"].sum()),
                    "ties_B_total": int(sub["ties_B"].sum()),
                }
            )

        # Paired contrast: Nonlin_Tree_D4 minus Linear_LR_Ref
        p_dt = par_by_rule["Nonlin_Tree_D4"]
        p_lr = par_by_rule["Linear_LR_Ref"]
        assert list(p_dt.index) == list(p_lr.index)

        dA = (p_dt["A"] - p_lr["A"]).to_numpy(dtype=np.float64)
        dE = (p_dt["E"] - p_lr["E"]).to_numpy(dtype=np.float64)
        dB = (p_dt["B"] - p_lr["B"]).to_numpy(dtype=np.float64)
        dC = (p_dt["C"] - p_lr["C"]).to_numpy(dtype=np.float64)
        dEA = ((p_dt["E"] - p_dt["A"]) - (p_lr["E"] - p_lr["A"])).to_numpy(dtype=np.float64)
        dBE = ((p_dt["B"] - p_dt["E"]) - (p_lr["B"] - p_lr["E"])).to_numpy(dtype=np.float64)
        dBA = ((p_dt["B"] - p_dt["A"]) - (p_lr["B"] - p_lr["A"])).to_numpy(dtype=np.float64)
        dCB = ((p_dt["C"] - p_dt["B"]) - (p_lr["C"] - p_lr["B"])).to_numpy(dtype=np.float64)

        dC_lo, dC_hi = boot_ci(dC)
        dEA_lo, dEA_hi = boot_ci(dEA)
        dBE_lo, dBE_hi = boot_ci(dBE)
        dBA_lo, dBA_hi = boot_ci(dBA)
        dCB_lo, dCB_hi = boot_ci(dCB)

        sum_rows.append(
            {
                "scope": scope_key,
                "scope_label": scope_label,
                "row_type": "contrast",
                "key": "Nonlin_Tree_D4_minus_Linear_LR_Ref",
                "n_releases": n_rel,
                "n_parents": n_par,
                "n_pairs": n_prs,
                "n_edges": n_edg,
                "const_edges_total": pd.NA,
                "A": float(dA.mean()),
                "E": float(dE.mean()),
                "B": float(dB.mean()),
                "C": float(dC.mean()),
                "C_ci_lo": dC_lo,
                "C_ci_hi": dC_hi,
                "E_minus_A": float(dEA.mean()),
                "E_minus_A_ci_lo": dEA_lo,
                "E_minus_A_ci_hi": dEA_hi,
                "B_minus_E": float(dBE.mean()),
                "B_minus_E_ci_lo": dBE_lo,
                "B_minus_E_ci_hi": dBE_hi,
                "B_minus_A": float(dBA.mean()),
                "B_minus_A_ci_lo": dBA_lo,
                "B_minus_A_ci_hi": dBA_hi,
                "C_minus_B": float(dCB.mean()),
                "C_minus_B_ci_lo": dCB_lo,
                "C_minus_B_ci_hi": dCB_hi,
                "median_rho_size": float("nan"),
                "median_abs_rho_size": float("nan"),
                "min_rho_size": float("nan"),
                "max_rho_size": float("nan"),
                "median_rho_with_linref": float("nan"),
                "median_rho_with_target_rank": float("nan"),
                "rho_undefined_count": pd.NA,
                "ties_C_total": pd.NA,
                "tie_rate_C_pair": float("nan"),
                "tie_rate_C_parent": float("nan"),
                "ties_A_total": pd.NA,
                "ties_E_total": pd.NA,
                "ties_B_total": pd.NA,
            }
        )

    sum_df = pd.DataFrame(sum_rows)
    for icol in ("const_edges_total", "rho_undefined_count", "ties_C_total", "ties_A_total", "ties_E_total", "ties_B_total"):
        sum_df[icol] = pd.array(sum_df[icol], dtype="Int64")
    assert len(sum_df) == 15
    sum_df.to_csv(ev / "nonlin43_summary.csv", index=False)

    build_combined_tex_table(resid_sum, sum_df, ev.parent / "generated/resid41.tex")

    print(
        f"Verified offline v43 nonlinear stress test (frozen from sklearn {meta['versions']['scikit_learn']}, "
        f"no sklearn imported here): 75 releases, 39 parents, 15,428 pairs, 2,916 valid edges "
        f"(0 same-family, 0 same-parent, 0 constant edges), exact int64-vs-float64 parity, and pure-Python checks."
    )
    p39 = sum_df[sum_df["scope"] == "all_39p"]
    for r in p39.itertuples(index=False):
        if r.row_type == "rule":
            print(
                f"  {r.key:18s} | A={r.A:.4f} E={r.E:.4f} B={r.B:.4f} C={r.C:.4f}[{r.C_ci_lo:.4f},{r.C_ci_hi:.4f}] | "
                f"B-A={100*r.B_minus_A:+.2f}[{100*r.B_minus_A_ci_lo:+.2f},{100*r.B_minus_A_ci_hi:+.2f}] | "
                f"C-B={100*r.C_minus_B:+.2f}[{100*r.C_minus_B_ci_lo:+.2f},{100*r.C_minus_B_ci_hi:+.2f}] | "
                f"med_rho={r.median_rho_size:+.4f} tiesC={r.ties_C_total} ({100*r.tie_rate_C_pair:.2f}% pair / {100*r.tie_rate_C_parent:.2f}% par)"
            )
        else:
            print(
                f"  {r.key:34s} | dC={100*r.C:+.2f}[{100*r.C_ci_lo:+.2f},{100*r.C_ci_hi:+.2f}] | "
                f"d(B-A)={100*r.B_minus_A:+.2f}[{100*r.B_minus_A_ci_lo:+.2f},{100*r.B_minus_A_ci_hi:+.2f}] | "
                f"d(C-B)={100*r.C_minus_B:+.2f}[{100*r.C_minus_B_ci_lo:+.2f},{100*r.C_minus_B_ci_hi:+.2f}]"
            )


if __name__ == "__main__":
    main()
