"""Strictly offline evaluation and verification for v46 raw matched-feature experiment.

Does NOT import scikit-learn and does NOT access external ARFF tables. Reads
frozen module-level ensemble scores (matched46_scores.npz), per-edge summaries
(matched46_edges.csv), and training metadata (matched46_meta.json) produced by
matched46_train.py, verifies all bundled SHA-256 digests, metadata parity,
exact int64-vs-float64 parity, and pure-Python exact-integer concordance across
all 75 targets x 6 conditions, then rebuilds:
  - matched46_releases.csv    (450 rows: 75 releases x 6 conditions)
  - matched46_summary.csv     (65 rows: 5 parent scopes x [6 conditions + 7 contrasts])
  - matched46_strata.csv      (33 rows: 3 feature-count strata x [6 conditions + 5 contrasts])
  - ../generated/matched46.tex (compact manuscript table for Section IV-H)

Run from source/evidence/:
    python -X utf8 -B matched46.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SEED = 42
REPS = 50000
PROP_PARENT = "PROMISE/prop"
LUCENE_MEMBERS = {"AEEEM/LC", "PROMISE/lucene-2.0", "PROMISE/lucene-2.2", "PROMISE/lucene-2.4"}
LUCENE_PARENT = "apache_lucene"

CONDITIONS = [
    ("LR_raw", "LR", "raw", "LR (raw)"),
    ("LR_rank", "LR", "rank", "LR (rank)"),
    ("LR_resid", "LR", "resid", "LR (rank-OLS resid.)"),
    ("RF_raw", "RF", "raw", "RF (raw)"),
    ("RF_rank", "RF", "rank", "RF (rank)"),
    ("RF_resid", "RF", "resid", "RF (rank-OLS resid.)"),
]

CONTRASTS_ALL = [
    ("RF_minus_LR_raw", "RF_raw", "LR_raw", r"RF ${}-{}$ LR (raw)"),
    ("RF_minus_LR_rank", "RF_rank", "LR_rank", r"RF ${}-{}$ LR (rank)"),
    ("RF_minus_LR_resid", "RF_resid", "LR_resid", r"RF ${}-{}$ LR (resid.)"),
    ("LR_resid_minus_rank", "LR_resid", "LR_rank", r"LR: resid.\ ${}-{}$ rank"),
    ("RF_resid_minus_rank", "RF_resid", "RF_rank", r"RF: resid.\ ${}-{}$ rank"),
    ("LR_rank_minus_raw", "LR_rank", "LR_raw", r"LR: rank ${}-{}$ raw"),
    ("RF_rank_minus_raw", "RF_rank", "RF_raw", r"RF: rank ${}-{}$ raw"),
]

CONTRASTS_PRIMARY = CONTRASTS_ALL[:5]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def boot_ci_idx(values: np.ndarray, ix: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    means = arr[ix].mean(axis=1)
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


def pure_python_verify_c(
    score_int: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    expected_c: float,
    expected_ties: int,
) -> None:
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


def summarize_scope(
    rel_df: pd.DataFrame,
    keep_parents: set[str],
    scope_key: str,
    scope_label: str,
    contrasts: list[tuple[str, str, str, str]],
    extra_meta: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    sub_scope = rel_df[rel_df["parent"].isin(keep_parents)].copy()
    ordered_parents = sorted(sub_scope["parent"].unique().tolist())
    n_par = len(ordered_parents)
    n_rel = int(sub_scope["target"].nunique())
    first_cond = CONDITIONS[0][0]
    n_prs = int(sub_scope[sub_scope["condition"] == first_cond]["n_pairs"].sum())
    n_edg = int(sub_scope[sub_scope["condition"] == first_cond]["n_sources"].sum())

    # Paired parent-cluster bootstrap draw matrix shared across all conditions & contrasts in scope
    ix = np.random.default_rng(SEED).integers(n_par, size=(REPS, n_par))

    par_by_cond: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, object]] = []
    for cond_key, model_name, repr_name, _ in CONDITIONS:
        sub = sub_scope[sub_scope["condition"] == cond_key]
        par = sub.groupby("parent", sort=True)[["A", "E", "B", "C", "tie_rate_C"]].mean().reindex(ordered_parents)
        assert len(par) == n_par
        par_by_cond[cond_key] = par

        A_v = par["A"].to_numpy(dtype=np.float64)
        E_v = par["E"].to_numpy(dtype=np.float64)
        B_v = par["B"].to_numpy(dtype=np.float64)
        C_v = par["C"].to_numpy(dtype=np.float64)
        ea_v = E_v - A_v
        be_v = B_v - E_v
        ba_v = B_v - A_v
        cb_v = C_v - B_v

        C_lo, C_hi = boot_ci_idx(C_v, ix)
        ea_lo, ea_hi = boot_ci_idx(ea_v, ix)
        be_lo, be_hi = boot_ci_idx(be_v, ix)
        ba_lo, ba_hi = boot_ci_idx(ba_v, ix)
        cb_lo, cb_hi = boot_ci_idx(cb_v, ix)

        valid_rho = sub["rho_size"].dropna()
        valid_abs = sub["abs_rho_size"].dropna()
        ties_c_tot = int(sub["ties_C"].sum())
        row: dict[str, object] = {
            "scope": scope_key,
            "scope_label": scope_label,
            "row_type": "condition",
            "key": cond_key,
            "model": model_name,
            "input_repr": repr_name,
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
            "rho_undefined_count": int(sub["rho_undefined"].sum()),
            "ties_C_total": ties_c_tot,
            "tie_rate_C_pair": float(ties_c_tot) / float(n_prs),
            "tie_rate_C_parent": float(par["tie_rate_C"].mean()),
            "ties_A_total": int(sub["ties_A"].sum()),
            "ties_E_total": int(sub["ties_E"].sum()),
            "ties_B_total": int(sub["ties_B"].sum()),
        }
        if extra_meta:
            row.update(extra_meta)
        rows.append(row)

    for c_key, lhs_key, rhs_key, _ in contrasts:
        pl = par_by_cond[lhs_key]
        pr = par_by_cond[rhs_key]
        assert list(pl.index) == list(pr.index)

        dA = (pl["A"] - pr["A"]).to_numpy(dtype=np.float64)
        dE = (pl["E"] - pr["E"]).to_numpy(dtype=np.float64)
        dB = (pl["B"] - pr["B"]).to_numpy(dtype=np.float64)
        dC = (pl["C"] - pr["C"]).to_numpy(dtype=np.float64)
        dEA = ((pl["E"] - pl["A"]) - (pr["E"] - pr["A"])).to_numpy(dtype=np.float64)
        dBE = ((pl["B"] - pl["E"]) - (pr["B"] - pr["E"])).to_numpy(dtype=np.float64)
        dBA = ((pl["B"] - pl["A"]) - (pr["B"] - pr["A"])).to_numpy(dtype=np.float64)
        dCB = ((pl["C"] - pl["B"]) - (pr["C"] - pr["B"])).to_numpy(dtype=np.float64)

        dC_lo, dC_hi = boot_ci_idx(dC, ix)
        dEA_lo, dEA_hi = boot_ci_idx(dEA, ix)
        dBE_lo, dBE_hi = boot_ci_idx(dBE, ix)
        dBA_lo, dBA_hi = boot_ci_idx(dBA, ix)
        dCB_lo, dCB_hi = boot_ci_idx(dCB, ix)

        row = {
            "scope": scope_key,
            "scope_label": scope_label,
            "row_type": "contrast",
            "key": c_key,
            "model": f"{lhs_key}_minus_{rhs_key}",
            "input_repr": "contrast",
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
            "rho_undefined_count": pd.NA,
            "ties_C_total": pd.NA,
            "tie_rate_C_pair": float("nan"),
            "tie_rate_C_parent": float("nan"),
            "ties_A_total": pd.NA,
            "ties_E_total": pd.NA,
            "ties_B_total": pd.NA,
        }
        if extra_meta:
            row.update(extra_meta)
        rows.append(row)
    return rows


def build_compact_tex_table(sum_df: pd.DataFrame, meta: dict[str, object], out_path: Path) -> None:
    """Write compact Table XVI (../generated/matched46.tex) for Section IV-H."""
    s39 = sum_df[sum_df["scope"] == "all_39p"]
    conds = s39[s39["row_type"] == "condition"].set_index("key")
    contrs = s39[s39["row_type"] == "contrast"].set_index("key")

    def fmt_pp_ci(val: float, lo: float, hi: float) -> str:
        return f"${100.0 * val:+.2f}$ [${100.0 * lo:+.2f}$, ${100.0 * hi:+.2f}$]"

    const_map = meta["fit_stats"]["constant_edges_strict"]
    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Post-hoc raw matched-feature classifier and representation stress test on the authors' frozen 1,645-edge HDP support (75 releases, 39 parents, 15,428 pairs; rank-ensemble aggregation).}\label{t:matched46}",
        r"\footnotesize\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        r"Condition / Paired contrast & $A$ & $E$ & $B$ & $C$ & $B{-}A$ (pp, 95\% CI) & $C{-}B$ (pp, 95\% CI) & Med.\ $\rho$ / $|\rho|$ & Ties ($C$)\\\midrule",
    ]
    for idx_c, (ckey, _, _, lbl) in enumerate(CONDITIONS):
        r = conds.loc[ckey]
        lines.append(
            f"{lbl} & {r['A']:.4f} & {r['E']:.4f} & {r['B']:.4f} & {r['C']:.4f} & "
            f"{fmt_pp_ci(r['B_minus_A'], r['B_minus_A_ci_lo'], r['B_minus_A_ci_hi'])} & "
            f"{fmt_pp_ci(r['C_minus_B'], r['C_minus_B_ci_lo'], r['C_minus_B_ci_hi'])} & "
            f"${r['median_rho_size']:+.4f}$ / ${r['median_abs_rho_size']:.4f}$ & "
            f"{int(r['ties_C_total'])} ({100.0 * float(r['tie_rate_C_pair']):.1f}\\%)\\\\"
        )
        if idx_c == 2:
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    for ckey, _, _, clbl in CONTRASTS_PRIMARY:
        r = contrs.loc[ckey]
        lines.append(
            f"{clbl} & \\multicolumn{{4}}{{r}}{{$\\Delta C$: {fmt_pp_ci(r['C'], r['C_ci_lo'], r['C_ci_hi'])}}} & "
            f"{fmt_pp_ci(r['B_minus_A'], r['B_minus_A_ci_lo'], r['B_minus_A_ci_hi'])} & "
            f"{fmt_pp_ci(r['C_minus_B'], r['C_minus_B_ci_lo'], r['C_minus_B_ci_hi'])} & --- & ---\\\\"
        )

    lines.extend(
        [
            r"\bottomrule\end{tabular}",
            r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
            r"Fixed post-hoc diagnostic swapping classifier and input representation on the authors' frozen 1,645 matched HDP edges (998 single-feature, 647 multi-feature; no fallback; source selection, Gain Ratio, and KS matches unchanged---not a native algorithm ranking and outside the nine-rule and 28-entry panels). "
            r"Per-release unlabeled inputs: raw cleaned matched columns, within-release average midrank/$N$, and exact rational OLS residuals of rank/$N$ on LOC rank/$N$ with intercept (unlabeled target release allowed; source-only z-score standardization; target labels never touch preprocessing, scaling, or fitting). "
            r"Unweighted L2 logistic regression ($C=1$, L-BFGS, up to 2,000 iterations) and random forest (64 trees, depth 6, minimum leaf 10, all matched features per split, seed 42) aggregate equally across sources per target via exact integer doubled-midrank sums, retaining all constant edges "
            f"(LR: {const_map['LR_raw']}/{const_map['LR_rank']}/{const_map['LR_resid']}; RF: {const_map['RF_raw']}/{const_map['RF_rank']}/{const_map['RF_resid']} of 1,645). "
            r"Release-then-equal-parent 39-parent means and unadjusted paired parent-cluster bootstrap 95\% CIs (50,000 draws, seed 42; 0 of 75 releases have undefined $\rho$ in any condition). "
            r"Per-column linear rank-OLS residualization leaves final scores associated with size and supports neither causal or mechanistic claims nor native algorithm ranking.\end{minipage}",
            r"\end{table*}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    p_scores = ev / "matched46_scores.npz"
    p_edges = ev / "matched46_edges.csv"
    p_meta = ev / "matched46_meta.json"
    p_mod = ev / "modules.npz"
    p_idx = ev / "native44_index.csv"
    p_man = ev / "inputs/p04/p0_4_rerun_manifest_sha256.json"
    p_pairs = ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv"

    meta_txt = p_meta.read_text(encoding="utf8")
    local_pat = "[A-Za-z]" + r":[/\\]|/" + "Users/|/" + "home/"
    assert not re.search(local_pat, meta_txt), "Local path leaked in matched46_meta.json"
    meta = json.loads(meta_txt)

    S = np.load(p_scores)
    meta_npz = json.loads(str(S["__meta__"].item()))
    assert meta == meta_npz, "Metadata mismatch between matched46_meta.json and matched46_scores.npz"

    for rel, expected_h in meta["bundled_input_sha256"].items():
        actual_h = sha256_file(ev / rel)
        assert actual_h == expected_h, f"Bundled input SHA-256 mismatch for {rel}"

    M = np.load(p_mod)
    idx_df = read_csv(p_idx)
    edges_df = read_csv(p_edges)
    pm: dict[str, str] = json.loads(p_man.read_text(encoding="utf8"))["corrected_parent_mapping"]
    pairs = read_csv(p_pairs)

    targets = sorted(pm.keys())
    assert len(targets) == 75 and len(set(pm.values())) == 39
    assert {k for k, p in pm.items() if p == LUCENE_PARENT} == LUCENE_MEMBERS
    assert len(pairs) == 15428

    sh_idx = idx_df[idx_df["nmatch"] > 0].copy()
    assert len(sh_idx) == 1645
    assert len(edges_df) == 1645 * len(CONDITIONS)

    # Verify per-edge CSV matches native44_index.csv shared edges and metadata constant counts
    sh_keys = set(zip(sh_idx["id"].astype(int), sh_idx["source"], sh_idx["target"], sh_idx["nmatch"].astype(int)))
    for cond_key, _, _, _ in CONDITIONS:
        sub_e = edges_df[edges_df["condition"] == cond_key]
        assert len(sub_e) == 1645
        e_keys = set(zip(sub_e["id"].astype(int), sub_e["source"], sub_e["target"], sub_e["nmatch"].astype(int)))
        assert e_keys == sh_keys, cond_key
        assert int(sub_e["is_constant"].sum()) == int(meta["fit_stats"]["constant_edges_strict"][cond_key]), cond_key

    const_by_tc = (
        edges_df.groupby(["target", "condition"])["is_constant"].sum().to_dict()
    )
    const_1f_by_tc = (
        edges_df[edges_df["is_multi"] == 0].groupby(["target", "condition"])["is_constant"].sum().to_dict()
    )
    const_mf_by_tc = (
        edges_df[edges_df["is_multi"] == 1].groupby(["target", "condition"])["is_constant"].sum().to_dict()
    )

    pair_groups = {f"{f}/{p}": g for (f, p), g in pairs.groupby(["family", "project"], sort=True)}
    assert sorted(pair_groups.keys()) == targets

    rel_rows: list[dict[str, object]] = []
    rel_rows_1f: list[dict[str, object]] = []
    rel_rows_mf: list[dict[str, object]] = []
    tot_modules = 0
    tot_pairs = 0

    for t in targets:
        tp = pm[t]
        y = M[f"{t}/y"].ravel().astype(np.int64)
        loc_raw = M[f"{t}/ManualDown_Size"].ravel()
        loc = loc_raw.astype(np.int64)
        assert np.all(loc > 0) and set(np.unique(y).tolist()) == {0, 1}, t
        n_mod = int(len(y))
        tot_modules += n_mod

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
        m_pairs = int(len(h))
        tot_pairs += m_pairs

        srcs = [str(s) for s in S[f"{t}/sources"].tolist()]
        srcs_1f = [str(s) for s in S[f"{t}/sources_1feat"].tolist()]
        srcs_mf = [str(s) for s in S[f"{t}/sources_mfeat"].tolist()]
        assert len(srcs) == len(srcs_1f) + len(srcs_mf) and len(srcs) >= 9
        assert sorted(srcs) == sorted(srcs_1f + srcs_mf)
        expected_srcs = sh_idx[sh_idx["target"] == t]["source"].tolist()
        assert srcs == expected_srcs, t

        for cond_key, model_name, repr_name, _ in CONDITIONS:
            s_all = S[f"{t}/{cond_key}_sum2r"].ravel()
            s_flt = S[f"{t}/{cond_key}_mean_rank"].ravel()
            s_1f = S[f"{t}/{cond_key}_1feat_sum2r"].ravel()
            s_mf = S[f"{t}/{cond_key}_mfeat_sum2r"].ravel()
            assert s_all.dtype == np.int64 and s_1f.dtype == np.int64 and s_mf.dtype == np.int64
            assert s_flt.dtype == np.float64 and len(s_all) == n_mod
            assert np.array_equal(s_all, s_1f + s_mf), (t, cond_key)
            denom = 2.0 * float(n_mod) * float(len(srcs))
            assert float(np.max(np.abs(s_flt - s_all.astype(np.float64) / denom))) < 1e-15

            def eval_vec(
                vec_i: np.ndarray,
                n_src: int,
                c_edg: int,
                check_flt: np.ndarray | None,
                run_py_check: bool,
            ) -> dict[str, object]:
                A = auc_panel25(vec_i, a, b)
                E = auc_panel25(vec_i, e_pos, e_neg)
                B = auc_panel25(vec_i, h, z)
                C = float((np.sign(vec_i[h] - vec_i[z]).mean() + 1.0) / 2.0)
                ties_C = int((vec_i[h] == vec_i[z]).sum())
                if run_py_check:
                    pure_python_verify_c(vec_i, h, z, C, ties_C)
                f_diff = 0.0
                f_tdiff = 0
                if check_flt is not None:
                    f_diff = max(
                        abs(A - auc_panel25(check_flt, a, b)),
                        abs(E - auc_panel25(check_flt, e_pos, e_neg)),
                        abs(B - auc_panel25(check_flt, h, z)),
                        abs(C - float((np.sign(check_flt[h] - check_flt[z]).mean() + 1.0) / 2.0)),
                    )
                    f_tdiff = ties_C - int((check_flt[h] == check_flt[z]).sum())
                ties_A = count_cross_ties(vec_i, a, b)
                ties_E = count_cross_ties(vec_i, e_pos, e_neg)
                ties_B = count_cross_ties(vec_i, h, z)
                rho_sz, abs_rho_sz, rho_undef = safe_spearman(loc, vec_i)
                return {
                    "target": t,
                    "parent": tp,
                    "is_prop": int(tp == PROP_PARENT),
                    "condition": cond_key,
                    "model": model_name,
                    "input_repr": repr_name,
                    "n_modules": n_mod,
                    "n_sources": n_src,
                    "n_sources_1feat": len(srcs_1f),
                    "n_sources_mfeat": len(srcs_mf),
                    "const_edges": c_edg,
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
                    "ties_C": ties_C,
                    "tie_rate_C": float(ties_C) / float(m_pairs),
                    "ties_A": ties_A,
                    "tie_rate_A": float(ties_A) / float(len(a) * len(b)),
                    "ties_E": ties_E,
                    "tie_rate_E": float(ties_E) / float(len(e_pos) * len(e_neg)),
                    "ties_B": ties_B,
                    "tie_rate_B": float(ties_B) / float(m_pairs * m_pairs),
                    "n_unique_scores": int(len(np.unique(vec_i))),
                    "float_vs_int_max_stage_diff": float(f_diff),
                    "float_vs_int_ties_C_diff": int(f_tdiff),
                }

            rel_rows.append(
                eval_vec(s_all, len(srcs), int(const_by_tc.get((t, cond_key), 0)), s_flt, True)
            )
            rel_rows_1f.append(
                eval_vec(s_1f, len(srcs_1f), int(const_1f_by_tc.get((t, cond_key), 0)), None, False)
            )
            rel_rows_mf.append(
                eval_vec(s_mf, len(srcs_mf), int(const_mf_by_tc.get((t, cond_key), 0)), None, False)
            )

    assert (tot_modules, tot_pairs) == (129962, 15428)
    rel_df = pd.DataFrame(rel_rows)
    rel_1f_df = pd.DataFrame(rel_rows_1f)
    rel_mf_df = pd.DataFrame(rel_rows_mf)
    assert len(rel_df) == 450 and len(rel_1f_df) == 450 and len(rel_mf_df) == 450
    assert float(rel_df["float_vs_int_max_stage_diff"].max()) < 1e-12
    assert int(rel_df["float_vs_int_ties_C_diff"].abs().max()) == 0
    rel_df.to_csv(ev / "matched46_releases.csv", index=False)

    # Hierarchical release-then-parent summary across 5 parent scopes
    base_rel = rel_df[rel_df["condition"] == CONDITIONS[0][0]]
    parent_pairs = base_rel.groupby("parent", sort=True)["n_pairs"].sum()
    scopes = [
        ("all_39p", "All 39 parents (primary)", set(parent_pairs.index)),
        ("no_prop_38p", "Excluding PROMISE/prop (38 parents)", set(parent_pairs.index[parent_pairs.index != PROP_PARENT])),
        ("min5_37p", "Parents with >= 5 pairs (37 parents)", set(parent_pairs.index[parent_pairs >= 5])),
        ("min10_35p", "Parents with >= 10 pairs (35 parents)", set(parent_pairs.index[parent_pairs >= 10])),
        ("min25_31p", "Parents with >= 25 pairs (31 parents)", set(parent_pairs.index[parent_pairs >= 25])),
    ]

    sum_rows: list[dict[str, object]] = []
    for skey, slabel, keep_p in scopes:
        sum_rows.extend(summarize_scope(rel_df, keep_p, skey, slabel, CONTRASTS_ALL))

    sum_df = pd.DataFrame(sum_rows)
    for icol in ("const_edges_total", "rho_undefined_count", "ties_C_total", "ties_A_total", "ties_E_total", "ties_B_total"):
        sum_df[icol] = pd.array(sum_df[icol], dtype="Int64")
    assert len(sum_df) == 5 * (len(CONDITIONS) + len(CONTRASTS_ALL))
    sum_df.to_csv(ev / "matched46_summary.csv", index=False)

    # Single-feature vs multi-feature stratification on common target support
    t_1f_cov = set(rel_1f_df[rel_1f_df["n_sources"] > 0]["target"].unique())
    t_mf_cov = set(rel_mf_df[rel_mf_df["n_sources"] > 0]["target"].unique())
    common_t = sorted(t_1f_cov & t_mf_cov)
    common_p = {pm[t] for t in common_t}
    assert len(common_t) == 75 and len(common_p) == 39

    strata_rows: list[dict[str, object]] = []
    for st_key, st_label, st_df, min_src_col in [
        ("all_1645_common", "All matched edges (1,645; common support)", rel_df, "n_sources"),
        ("single_feat_998_common", "Single-feature edges only (nmatch==1, 998; common support)", rel_1f_df, "n_sources"),
        ("multi_feat_647_common", "Multi-feature edges only (nmatch>=2, 647; common support)", rel_mf_df, "n_sources"),
    ]:
        sub_st = st_df[st_df["target"].isin(common_t)]
        min_src = int(sub_st[sub_st["condition"] == CONDITIONS[0][0]][min_src_col].min())
        extra = {
            "stratum": st_key,
            "min_sources_per_target": min_src,
            "common_targets_covered": len(common_t),
            "common_parents_covered": len(common_p),
            "excluded_targets": "",
            "note": "descriptive_stratification_only_not_causal_effect",
        }
        strata_rows.extend(summarize_scope(sub_st, common_p, st_key, st_label, CONTRASTS_PRIMARY, extra_meta=extra))

    strata_df = pd.DataFrame(strata_rows)
    for icol in ("const_edges_total", "rho_undefined_count", "ties_C_total", "ties_A_total", "ties_E_total", "ties_B_total"):
        strata_df[icol] = pd.array(strata_df[icol], dtype="Int64")
    assert len(strata_df) == 3 * (len(CONDITIONS) + len(CONTRASTS_PRIMARY))
    strata_df.to_csv(ev / "matched46_strata.csv", index=False)

    build_compact_tex_table(sum_df, meta, ev.parent / "generated/matched46.tex")

    print(
        f"Verified offline v46 raw matched-feature experiment (frozen from sklearn "
        f"{meta['versions']['scikit_learn']}, no sklearn imported here): 75 releases, 39 parents, "
        f"15,428 pairs, 1,645 edges (998 single-feat, 647 multi-feat; common support 75/75 targets, "
        f"39/39 parents), exact int64-vs-float64 parity, and pure-Python checks."
    )
    p39 = sum_df[sum_df["scope"] == "all_39p"]
    for r in p39.itertuples(index=False):
        if r.row_type == "condition":
            print(
                f"  {r.key:10s} | A={r.A:.4f} E={r.E:.4f} B={r.B:.4f} C={r.C:.4f}[{r.C_ci_lo:.4f},{r.C_ci_hi:.4f}] | "
                f"B-A={100*r.B_minus_A:+.2f}[{100*r.B_minus_A_ci_lo:+.2f},{100*r.B_minus_A_ci_hi:+.2f}] | "
                f"C-B={100*r.C_minus_B:+.2f}[{100*r.C_minus_B_ci_lo:+.2f},{100*r.C_minus_B_ci_hi:+.2f}] | "
                f"med_rho={r.median_rho_size:+.4f} med_|rho|={r.median_abs_rho_size:.4f} undef={r.rho_undefined_count} "
                f"tiesC={r.ties_C_total}({100*r.tie_rate_C_pair:.1f}%) const={r.const_edges_total}"
            )
        else:
            print(
                f"  {r.key:22s} | dC={100*r.C:+.2f}[{100*r.C_ci_lo:+.2f},{100*r.C_ci_hi:+.2f}] | "
                f"d(B-A)={100*r.B_minus_A:+.2f}[{100*r.B_minus_A_ci_lo:+.2f},{100*r.B_minus_A_ci_hi:+.2f}] | "
                f"d(C-B)={100*r.C_minus_B:+.2f}[{100*r.C_minus_B_ci_lo:+.2f},{100*r.C_minus_B_ci_hi:+.2f}]"
            )


if __name__ == "__main__":
    main()
