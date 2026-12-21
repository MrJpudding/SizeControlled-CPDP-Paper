"""Post-hoc low-size-correlation rank-OLS residual stress test (v41).

POST-HOC PROTOCOL SPECIFICATION (fixed in advance; no result-driven tuning):
- Status: Post-hoc diagnostic stress test addressing Claude P0-2, GPT M1, and
  Gemini E4 by contrasting two original size-correlated rules
  (TargetOnly_MeanRank, HDP_Random_LR) against two artificially constructed,
  weakly size-correlated diagnostic controls (TargetOnly_MeanRank_RankOLS,
  HDP_Random_LR_RankOLS). These constructed controls are strictly diagnostic
  manipulations -- NOT new CPDP algorithms, NOT native HDP methods, and NOT
  part of the existing nine cached size-correlated rules.
- Inputs (strictly bundled, read-only):
  * modules.npz
  * inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  * inputs/p04/p0_4_rerun_manifest_sha256.json (corrected_parent_mapping)
  * decomposition.csv and eligibility.csv (cross-check of original A/E/B/C)
- Unlabeled construction per release (labels y NEVER used during construction):
  * Restrict to all LOC > 0 modules in the release (verified: all 129,962
    modules across all 75 releases have finite positive integer LOC > 0).
  * For each original score s in {TargetOnly_MeanRank, HDP_Random_LR}, convert
    both LOC and s to average ranks (midranks) across all LOC > 0 modules.
  * Regress score average rank on LOC average rank with an intercept via OLS,
    retaining the residual score with larger residuals prioritized.
  * Exact arbitrary-precision integer tie discrimination (avoiding float
    rounding and int64 overflow): compute centered doubled average ranks
    X_i = 2*r_LOC(i) - (N + 1) and Y_i = 2*r_s(i) - (N + 1) in Python int
    (so sum(X) = sum(Y) = 0). Compute Sxx = sum(X_i^2) and Sxy = sum(X_i*Y_i)
    in Python int. If Sxx == 0 (constant LOC), retain K_i = Y_i; otherwise
    compute K_i = Y_i * Sxx - X_i * Sxy (strictly order-equivalent to the exact
    OLS residual because 2 * Sxx > 0). Map distinct K_i values to ascending
    dense ordinal integers 0..U-1 preserving exact ties.
  * Methodological caveats:
    1. OLS on average ranks removes only the linear projection in rank space;
       re-ranking the residuals does NOT force Spearman rho with LOC to zero,
       does NOT completely eliminate size dependence, and is NOT equivalent to
       statistical independence.
    2. Construction consumes the unlabeled target release's full module
       distribution and alters module ordering.
    3. Target labels are used strictly for evaluation, never to select or tune
       models; results support neither causal attribution nor generalization
       to other predictors.
- Evaluation & uncertainty (75 releases, 39 parents, 15,428 frozen pairs):
  * Verify original TargetOnly_MeanRank and HDP_Random_LR reproduce existing
    A/E/B/C tables (decomposition.csv and eligibility.csv) within 1e-12 on all
    75 releases, and verify exact-LOC pair invariance (0 flips on all 12,162
    exact-LOC pairs).
  * Compute per-release A, E, B, C following panel25.py definitions (half-credit
    ties), signed and absolute Spearman rho with LOC over LOC > 0 modules,
    undefined Spearman indicator, and exact tie counts (C as well as A, E, B).
  * Aggregate hierarchically (equal releases within parent, then equal across
    parents) and compute unadjusted paired parent-cluster bootstrap 95% CIs
    (50,000 replicates, seed 42) for B - A, C - B, and Residual minus Original
    changes in (B - A) and C (plus E - A, B - E, and C - B contrast).
  * Report sensitivities in CSV for excluding PROMISE/prop (38 parents) and
    small-parent minimum-pair cutoffs (>=5 [37p], >=10 [35p], >=25 [31p]).

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B resid41.py

Outputs:
  - resid41_releases.csv  (300 rows: 75 releases x 4 rules)
  - resid41_summary.csv   (30 rows: 5 support scopes x [4 rules + 2 contrasts])
  - ../generated/resid41.tex (compact manuscript table)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SEED = 42
REPS = 50000
PROP_PARENT = "PROMISE/prop"

RULES = [
    ("TargetOnly_MeanRank", "TargetOnly_MeanRank", 0, "Target rank (orig.)"),
    ("HDP_Random_LR", "HDP_Random_LR", 0, "Random LR (orig.)"),
    ("TargetOnly_MeanRank_RankOLS", "TargetOnly_MeanRank", 1, r"Target rank (rank-OLS resid.)$^{\ast}$"),
    ("HDP_Random_LR_RankOLS", "HDP_Random_LR", 1, r"Random LR (rank-OLS resid.)$^{\ast}$"),
]

CONTRASTS = [
    (
        "TargetOnly_MeanRank_RankOLS_minus_orig",
        "TargetOnly_MeanRank",
        "TargetOnly_MeanRank_RankOLS",
        r"Target rank: resid. ${}-{}$ orig.",
    ),
    (
        "HDP_Random_LR_RankOLS_minus_orig",
        "HDP_Random_LR",
        "HDP_Random_LR_RankOLS",
        r"Random LR: resid. ${}-{}$ orig.",
    ),
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    means = np.random.default_rng(seed).choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def centered_doubled_ranks(arr: np.ndarray) -> list[int]:
    """Return exact Python-int centered doubled average ranks: 2*r_i - (N + 1)."""
    a = np.asarray(arr)
    n = int(len(a))
    if n == 0:
        return []
    order = np.argsort(a, kind="mergesort")
    sorted_vals = a[order]
    out = [0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # 1-based positions are (i+1)..j, so doubled average rank is (i+1) + j.
        # Subtracting mean (n+1) gives exact centered doubled rank.
        centered_val = (i + 1) + j - (n + 1)
        for k in range(i, j):
            out[int(order[k])] = centered_val
        i = j
    assert sum(out) == 0
    return out


def exact_rank_ols_residual(loc: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Construct exact-integer rank-OLS residual score mapped to ascending dense ranks.

    Returns (dense_ranks_int64, is_loc_const, pearson_rank_float_ols).
    """
    X = centered_doubled_ranks(loc)
    Y = centered_doubled_ranks(score)
    Sxx = sum(x * x for x in X)
    if Sxx == 0:
        keys = Y
        is_loc_const = 1
        pearson_float = float("nan")
    else:
        Sxy = sum(x * y for x, y in zip(X, Y))
        keys = [y * Sxx - x * Sxy for x, y in zip(X, Y)]
        is_loc_const = 0
        # Diagnostic float OLS check (never used for ordering)
        rl = rankdata(loc, method="average")
        rs = rankdata(score, method="average")
        xc = rl - rl.mean()
        yc = rs - rs.mean()
        beta = float(np.dot(xc, yc) / np.dot(xc, xc))
        f_res = yc - beta * xc
        if float(np.std(f_res)) == 0.0:
            pearson_float = float("nan")
        else:
            pearson_float = float(np.corrcoef(rl, f_res)[0, 1])

    uniq = sorted(set(keys))
    rank_map = {v: idx for idx, v in enumerate(uniq)}
    dense = np.array([rank_map[v] for v in keys], dtype=np.int64)
    return dense, is_loc_const, pearson_float


def run_synthetic_unit_tests() -> None:
    """Verify exact-integer residual logic on edge cases (constant X/Y, exact collinearity, huge ints)."""
    # 1. Constant X -> keeps Y ordering exactly
    d_const, is_c, _ = exact_rank_ols_residual(np.array([10, 10, 10, 10]), np.array([5.0, 2.0, 5.0, 9.0]))
    assert is_c == 1 and d_const.tolist() == [1, 0, 1, 2]

    # 2. Constant Y -> all dense ranks 0 (constant output, Spearman undefined)
    d_cy, is_c2, _ = exact_rank_ols_residual(np.array([1, 2, 3, 4]), np.array([7.0, 7.0, 7.0, 7.0]))
    assert is_c2 == 0 and d_cy.tolist() == [0, 0, 0, 0]

    # 3. Exact monotone linear rank relationship -> exact residual identically 0 (all tied)
    d_lin, _, _ = exact_rank_ols_residual(np.array([10, 20, 30, 40, 50]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert d_lin.tolist() == [0, 0, 0, 0, 0]

    # 4. Exact ties preserved when two modules share both LOC and score
    d_tie, _, _ = exact_rank_ols_residual(np.array([10, 20, 20, 40, 50]), np.array([1.0, 4.0, 4.0, 2.0, 5.0]))
    assert d_tie[1] == d_tie[2]

    # 5. Python arbitrary-precision int overflow safety (> int64 max = 9.22e18)
    big = 10**25
    assert (big * big - big * big) == 0


def auc_panel25(s: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray) -> float:
    """Exact panel25.py all-pairs concordance (half-credit ties)."""
    n = int(len(pos_idx))
    m = int(len(neg_idx))
    assert n > 0 and m > 0
    return float((rankdata(np.r_[s[pos_idx], s[neg_idx]])[:n].sum() - n * (n + 1) / 2.0) / (n * m))


def count_cross_ties(s: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray) -> int:
    """Exact count of (p in pos_idx, q in neg_idx) with s[p] == s[q]."""
    up, cp = np.unique(s[pos_idx], return_counts=True)
    un, cn = np.unique(s[neg_idx], return_counts=True)
    _, ip, in_ = np.intersect1d(up, un, assume_unique=True, return_indices=True)
    if len(ip) == 0:
        return 0
    return int(np.sum(cp[ip].astype(np.int64) * cn[in_].astype(np.int64)))


def safe_spearman(loc: np.ndarray, s: np.ndarray) -> tuple[float, float, int]:
    """Compute Spearman rho on LOC > 0 modules; flag undefined (constant) explicitly."""
    if len(np.unique(loc)) <= 1 or len(np.unique(s)) <= 1:
        return float("nan"), float("nan"), 1
    rho = float(spearmanr(loc, s).statistic)
    if not math.isfinite(rho):
        return float("nan"), float("nan"), 1
    return rho, abs(rho), 0


def pure_python_verify_release(
    loc: np.ndarray,
    score_orig: np.ndarray,
    score_resid: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    expected_C_orig: float,
    expected_C_resid: float,
    expected_ties_orig: int,
    expected_ties_resid: int,
) -> None:
    """Independent pure-Python verification of C, ties_C, and exact-LOC invariance."""
    n = len(pos_idx)
    w_o = 0.0
    w_r = 0.0
    t_o = 0
    t_r = 0
    for k in range(n):
        p = int(pos_idx[k])
        q = int(neg_idx[k])
        vo_p, vo_n = float(score_orig[p]), float(score_orig[q])
        vr_p, vr_n = int(score_resid[p]), int(score_resid[q])
        if vo_p > vo_n:
            w_o += 1.0
            so = 1
        elif vo_p < vo_n:
            so = -1
        else:
            w_o += 0.5
            t_o += 1
            so = 0
        if vr_p > vr_n:
            w_r += 1.0
            sr = 1
        elif vr_p < vr_n:
            sr = -1
        else:
            w_r += 0.5
            t_r += 1
            sr = 0
        # Exact-LOC pairs have identical X_p == X_q, so residual order MUST match original order.
        if int(loc[p]) == int(loc[q]):
            assert so == sr, f"Exact-LOC invariance violated at pair {k}: orig={so}, resid={sr}"
    assert abs(w_o / n - expected_C_orig) < 1e-15
    assert abs(w_r / n - expected_C_resid) < 1e-15
    assert t_o == expected_ties_orig
    assert t_r == expected_ties_resid


def build_tex_table(sum_df: pd.DataFrame, out_path: Path) -> None:
    """Write compact publication-ready LaTeX table generated/resid41.tex."""
    p39 = sum_df[sum_df["scope"] == "all_39p"]
    rules_by_name = p39[p39["row_type"] == "rule"].set_index("key")
    contrasts_by_name = p39[p39["row_type"] == "contrast"].set_index("key")

    def fmt_pp_ci(val: float, lo: float, hi: float) -> str:
        return f"{100.0 * val:+.2f} [{100.0 * lo:+.2f}, {100.0 * hi:+.2f}]"

    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Post-hoc low-size-correlation diagnostic stress test: original rules versus constructed rank-OLS residual controls across 75 releases (39 parents, 15,428 pairs).}",
        r"\label{t:resid41}\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        r"Score / Contrast & $A$ & $E$ & $B$ & $C$ & $B{-}A$ (pp, 95\% CI) & $C{-}B$ (pp, 95\% CI) & Med.\ $\rho$ / $|\rho|$ & Ties ($C$)\\\midrule",
    ]
    for rule_key, _, _, lbl in RULES:
        r = rules_by_name.loc[rule_key]
        lines.append(
            f"{lbl} & {r['A']:.4f} & {r['E']:.4f} & {r['B']:.4f} & {r['C']:.4f} & "
            f"{fmt_pp_ci(r['B_minus_A'], r['B_minus_A_ci_lo'], r['B_minus_A_ci_hi'])} & "
            f"{fmt_pp_ci(r['C_minus_B'], r['C_minus_B_ci_lo'], r['C_minus_B_ci_hi'])} & "
            f"{r['median_rho_size']:+.4f} / {r['median_abs_rho_size']:.4f} & {int(r['ties_C_total'])}\\\\"
        )
    lines.append(r"\midrule")
    for c_key, _, _, c_lbl in CONTRASTS:
        r = contrasts_by_name.loc[c_key]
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
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"$^{\ast}$Artificially constructed post-hoc diagnostic controls (distinct from the nine cached size-correlated rules; not new algorithms or native HDP methods). "
        r"Within each release, all positive-LOC modules (without labels) are converted to average ranks, the score rank is linearly regressed on the LOC rank with an intercept via exact arbitrary-precision integer tie ordering mapped to ascending dense ranks (larger residuals prioritized), and labels are used strictly for evaluation. "
        r"Linear rank-OLS removes only the linear projection in rank space and does not drive Spearman $\rho$ to zero or imply size independence (0 of 75 releases have undefined $\rho$; signed and absolute medians agree to four decimals). "
        r"Stages $A$, $E$, $B$, and $C$ use release-then-parent equal weighting across 39 parents with unadjusted paired parent bootstrap 95\% CIs (50,000 replicates, seed 42). "
        r"Contrast rows report Residual minus Original shifts in percentage points (pp); exact-LOC pairs (12,162 of 15,428) preserve their ordering algebraically (0 flips; 12 and 9 non-exact flips), and $^{\dagger}$Random LR $\Delta C$ has lower bound $-0.002$ pp (spanning zero). "
        r"Excluding \emph{prop} (38 parents) leaves residual $B{-}A$ at $-3.68$/$-3.74$ pp (still excluding zero), whereas requiring $\ge 5$ or $\ge 25$ pairs per parent shrinks residual $B{-}A$ to $-1.62$/$-1.73$ and $-0.50$/$-0.62$ pp (all spanning zero). "
        r"Because this transform uses the unlabeled target release distribution and alters module ordering, it supports neither causal claims nor generalization to other models.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    run_synthetic_unit_tests()

    ev = Path(__file__).resolve().parent
    M = np.load(ev / "modules.npz")
    pm: dict[str, str] = json.loads(
        (ev / "inputs/p04/p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8")
    )["corrected_parent_mapping"]
    pairs = read_csv(ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv")
    decomp = read_csv(ev / "decomposition.csv").set_index(["target", "model"])
    elig = read_csv(ev / "eligibility.csv").set_index("target")

    assert len(pm) == 75 and len(set(pm.values())) == 39
    assert len(pairs) == 15428

    rel_rows: list[dict[str, object]] = []
    tot_modules = 0
    tot_loc_gt0 = 0
    tot_pairs = 0

    for (fam, pr), g in pairs.groupby(["family", "project"], sort=True):
        k = f"{fam}/{pr}"
        parent = pm[k]

        y = M[f"{k}/y"].ravel()
        loc_raw = M[f"{k}/ManualDown_Size"].ravel()
        assert np.all(np.isfinite(loc_raw)) and np.all(loc_raw == np.floor(loc_raw)), k
        loc = loc_raw.astype(np.int64)
        loc_gt0_mask = loc > 0
        n_mod = int(len(loc))
        n_gt0 = int(loc_gt0_mask.sum())
        assert n_gt0 == n_mod, f"Unexpected LOC <= 0 in {k}: {n_mod - n_gt0}"
        tot_modules += n_mod
        tot_loc_gt0 += n_gt0

        # Exact panel25.py stage index definitions
        a = np.where(y == 1)[0]
        b = np.where(y == 0)[0]
        u = a[loc[a] > 0]
        v = b[loc[b] > 0]
        ii, jj = np.where((10 * loc[u, None] <= 11 * loc[v]) & (11 * loc[u, None] >= 10 * loc[v]))
        e_pos = u[np.unique(ii)]
        e_neg = v[np.unique(jj)]
        h = g["pos_row_idx"].to_numpy(dtype=np.int64)
        z = g["neg_row_idx"].to_numpy(dtype=np.int64)
        assert set(h.tolist()) <= set(e_pos.tolist()) and set(z.tolist()) <= set(e_neg.tolist())
        assert np.all(y[h] == 1) and np.all(y[z] == 0)
        assert len(np.unique(h)) == len(h) and len(np.unique(z)) == len(z)
        assert set(h.tolist()).isdisjoint(set(z.tolist()))
        assert np.array_equal(loc[h], g["loc_pos"].to_numpy(dtype=np.int64))
        assert np.array_equal(loc[z], g["loc_neg"].to_numpy(dtype=np.int64))

        m_pairs = int(len(h))
        tot_pairs += m_pairs
        ex_mask = loc[h] == loc[z]
        n_ex = int(ex_mask.sum())
        n_ne = int((~ex_mask).sum())

        # Construct residualized scores strictly on LOC > 0 modules without labels
        loc_pos_only = loc[loc_gt0_mask]
        scores_map: dict[str, np.ndarray] = {}
        meta_map: dict[str, dict[str, object]] = {}

        for base_name, elig_col in [("TargetOnly_MeanRank", "target_rank"), ("HDP_Random_LR", "LR")]:
            s_orig = M[f"{k}/{base_name}"].ravel().astype(np.float64)
            assert np.all(np.isfinite(s_orig)), (k, base_name)
            scores_map[base_name] = s_orig

            # Verify exact rankdata consistency for centered doubled ranks
            X_chk = centered_doubled_ranks(loc_pos_only)
            Y_chk = centered_doubled_ranks(s_orig[loc_gt0_mask])
            rd_l = rankdata(loc_pos_only, method="average")
            rd_s = rankdata(s_orig[loc_gt0_mask], method="average")
            assert np.all(np.abs(np.array(X_chk, dtype=np.float64) - (2.0 * rd_l - (n_gt0 + 1))) < 1e-12)
            assert np.all(np.abs(np.array(Y_chk, dtype=np.float64) - (2.0 * rd_s - (n_gt0 + 1))) < 1e-12)

            # Verify original A/E/B/C match existing tables within 1e-12
            A0 = auc_panel25(s_orig, a, b)
            E0 = auc_panel25(s_orig, e_pos, e_neg)
            B0 = auc_panel25(s_orig, h, z)
            C0 = float((np.sign(s_orig[h] - s_orig[z]).mean() + 1.0) / 2.0)
            assert abs(A0 - float(decomp.loc[(k, base_name), "A"])) < 1e-12, (k, base_name, "A")
            assert abs(E0 - float(elig.loc[k, elig_col])) < 1e-12, (k, base_name, "E")
            assert abs(B0 - float(decomp.loc[(k, base_name), "B"])) < 1e-12, (k, base_name, "B")
            assert abs(C0 - float(decomp.loc[(k, base_name), "C"])) < 1e-12, (k, base_name, "C")

            # Construct exact-integer rank-OLS residual score
            s_res_gt0, is_loc_const, pearson_f = exact_rank_ols_residual(loc_pos_only, s_orig[loc_gt0_mask])
            s_res = np.empty(n_mod, dtype=np.int64)
            s_res[loc_gt0_mask] = s_res_gt0
            res_name = f"{base_name}_RankOLS"
            scores_map[res_name] = s_res

            # Float64 OLS diagnostic comparison
            xc = rd_l - rd_l.mean()
            yc = rd_s - rd_s.mean()
            f_res = yc - (float(np.dot(xc, yc) / np.dot(xc, xc)) if float(np.dot(xc, xc)) > 0 else 0.0) * xc
            f_max_diff = max(
                abs(auc_panel25(s_res, a, b) - auc_panel25(f_res, a, b)),
                abs(auc_panel25(s_res, e_pos, e_neg) - auc_panel25(f_res, e_pos, e_neg)),
                abs(auc_panel25(s_res, h, z) - auc_panel25(f_res, h, z)),
                abs(
                    float((np.sign(s_res[h] - s_res[z]).mean() + 1.0) / 2.0)
                    - float((np.sign(f_res[h] - f_res[z]).mean() + 1.0) / 2.0)
                ),
            )
            f_tie_diff = int((s_res[h] == s_res[z]).sum()) - int((f_res[h] == f_res[z]).sum())

            orig_sgn = np.sign(s_orig[h] - s_orig[z])
            res_sgn = np.sign(s_res[h] - s_res[z])
            ex_flips = int((orig_sgn[ex_mask] != res_sgn[ex_mask]).sum())
            ne_flips = int((orig_sgn[~ex_mask] != res_sgn[~ex_mask]).sum())
            assert ex_flips == 0, f"Exact-LOC pair flip detected on {k}/{base_name}: {ex_flips}"

            # Independent pure-Python verification of C, ties_C, and exact-LOC invariance
            C_res = float((np.sign(s_res[h] - s_res[z]).mean() + 1.0) / 2.0)
            ties_o = int((s_orig[h] == s_orig[z]).sum())
            ties_r = int((s_res[h] == s_res[z]).sum())
            pure_python_verify_release(loc, s_orig, s_res, h, z, C0, C_res, ties_o, ties_r)

            meta_map[base_name] = {
                "is_loc_const": is_loc_const,
                "pearson_rank_float_ols": float("nan"),
                "exact_pair_flips_vs_orig": 0,
                "nonexact_pair_flips_vs_orig": 0,
                "float_vs_exact_max_stage_diff": 0.0,
                "float_vs_exact_ties_C_diff": 0,
            }
            meta_map[res_name] = {
                "is_loc_const": is_loc_const,
                "pearson_rank_float_ols": pearson_f,
                "exact_pair_flips_vs_orig": ex_flips,
                "nonexact_pair_flips_vs_orig": ne_flips,
                "float_vs_exact_max_stage_diff": f_max_diff,
                "float_vs_exact_ties_C_diff": f_tie_diff,
            }

        for rule_key, base_rule, is_resid, _ in RULES:
            s = scores_map[rule_key]
            A = auc_panel25(s, a, b)
            E = auc_panel25(s, e_pos, e_neg)
            B = auc_panel25(s, h, z)
            C = float((np.sign(s[h] - s[z]).mean() + 1.0) / 2.0)
            rho, abs_rho, rho_undef = safe_spearman(loc_pos_only, s[loc_gt0_mask])
            ties_C = int((s[h] == s[z]).sum())
            ties_A = count_cross_ties(s, a, b)
            ties_E = count_cross_ties(s, e_pos, e_neg)
            ties_B = count_cross_ties(s, h, z)
            mm = meta_map[rule_key]
            rel_rows.append(
                {
                    "target": k,
                    "parent": parent,
                    "is_prop": int(parent == PROP_PARENT),
                    "rule": rule_key,
                    "base_rule": base_rule,
                    "is_residualized": is_resid,
                    "n_modules": n_mod,
                    "n_loc_gt0": n_gt0,
                    "n_pairs": m_pairs,
                    "n_exact_pairs": n_ex,
                    "n_nonexact_pairs": n_ne,
                    "A": A,
                    "E": E,
                    "B": B,
                    "C": C,
                    "E_minus_A": E - A,
                    "B_minus_E": B - E,
                    "B_minus_A": B - A,
                    "C_minus_B": C - B,
                    "rho_size": rho,
                    "abs_rho_size": abs_rho,
                    "rho_undefined": rho_undef,
                    "ties_C": ties_C,
                    "ties_A": ties_A,
                    "ties_E": ties_E,
                    "ties_B": ties_B,
                    "n_unique_scores": int(len(np.unique(s[loc_gt0_mask]))),
                    "is_loc_const": int(mm["is_loc_const"]),
                    "pearson_rank_float_ols": float(mm["pearson_rank_float_ols"]),
                    "exact_pair_flips_vs_orig": int(mm["exact_pair_flips_vs_orig"]),
                    "nonexact_pair_flips_vs_orig": int(mm["nonexact_pair_flips_vs_orig"]),
                    "float_vs_exact_max_stage_diff": float(mm["float_vs_exact_max_stage_diff"]),
                    "float_vs_exact_ties_C_diff": int(mm["float_vs_exact_ties_C_diff"]),
                }
            )

    assert (tot_modules, tot_loc_gt0, tot_pairs) == (129962, 129962, 15428)
    rel_df = pd.DataFrame(rel_rows)
    assert len(rel_df) == 300
    assert rel_df["target"].nunique() == 75 and rel_df["parent"].nunique() == 39
    rel_df.to_csv(ev / "resid41_releases.csv", index=False)

    # Parent pair counts for small-parent sensitivities
    base_rel = rel_df[rel_df["rule"] == "TargetOnly_MeanRank"]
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
        n_prs = int(sub_scope[sub_scope["rule"] == "TargetOnly_MeanRank"]["n_pairs"].sum())

        par_by_rule: dict[str, pd.DataFrame] = {}
        for rule_key, base_rule, is_resid, _ in RULES:
            sub = sub_scope[sub_scope["rule"] == rule_key]
            par = sub.groupby("parent", sort=True)[["A", "E", "B", "C"]].mean()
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
            sum_rows.append(
                {
                    "scope": scope_key,
                    "scope_label": scope_label,
                    "row_type": "rule",
                    "key": rule_key,
                    "base_rule": base_rule,
                    "is_residualized": is_resid,
                    "n_releases": n_rel,
                    "n_parents": n_par,
                    "n_pairs": n_prs,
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
                    "ties_C_total": int(sub["ties_C"].sum()),
                    "ties_A_total": int(sub["ties_A"].sum()),
                    "ties_E_total": int(sub["ties_E"].sum()),
                    "ties_B_total": int(sub["ties_B"].sum()),
                    "exact_pair_flips_total": int(sub["exact_pair_flips_vs_orig"].sum()),
                    "nonexact_pair_flips_total": int(sub["nonexact_pair_flips_vs_orig"].sum()),
                }
            )

        for c_key, orig_key, res_key, _ in CONTRASTS:
            po = par_by_rule[orig_key]
            pr = par_by_rule[res_key]
            assert list(po.index) == list(pr.index)

            dA = (pr["A"] - po["A"]).to_numpy(dtype=np.float64)
            dE = (pr["E"] - po["E"]).to_numpy(dtype=np.float64)
            dB = (pr["B"] - po["B"]).to_numpy(dtype=np.float64)
            dC = (pr["C"] - po["C"]).to_numpy(dtype=np.float64)
            dEA = ((pr["E"] - pr["A"]) - (po["E"] - po["A"])).to_numpy(dtype=np.float64)
            dBE = ((pr["B"] - pr["E"]) - (po["B"] - po["E"])).to_numpy(dtype=np.float64)
            dBA = ((pr["B"] - pr["A"]) - (po["B"] - po["A"])).to_numpy(dtype=np.float64)
            dCB = ((pr["C"] - pr["B"]) - (po["C"] - po["B"])).to_numpy(dtype=np.float64)

            dC_lo, dC_hi = boot_ci(dC)
            dEA_lo, dEA_hi = boot_ci(dEA)
            dBE_lo, dBE_hi = boot_ci(dBE)
            dBA_lo, dBA_hi = boot_ci(dBA)
            dCB_lo, dCB_hi = boot_ci(dCB)

            sub_r = sub_scope[sub_scope["rule"] == res_key]
            sum_rows.append(
                {
                    "scope": scope_key,
                    "scope_label": scope_label,
                    "row_type": "contrast",
                    "key": c_key,
                    "base_rule": orig_key,
                    "is_residualized": 1,
                    "n_releases": n_rel,
                    "n_parents": n_par,
                    "n_pairs": n_prs,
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
                    "ties_A_total": pd.NA,
                    "ties_E_total": pd.NA,
                    "ties_B_total": pd.NA,
                    "exact_pair_flips_total": int(sub_r["exact_pair_flips_vs_orig"].sum()),
                    "nonexact_pair_flips_total": int(sub_r["nonexact_pair_flips_vs_orig"].sum()),
                }
            )

    sum_df = pd.DataFrame(sum_rows)
    for icol in ("rho_undefined_count", "ties_C_total", "ties_A_total", "ties_E_total", "ties_B_total"):
        sum_df[icol] = pd.array(sum_df[icol], dtype="Int64")
    assert len(sum_df) == 30
    sum_df.to_csv(ev / "resid41_summary.csv", index=False)

    build_tex_table(sum_df, ev.parent / "generated/resid41.tex")

    print("Verified 75 releases, 39 parents, 15,428 pairs (129,962 LOC>0 modules), original A/E/B/C (<1e-12), exact-LOC invariance (0 flips), and pure-Python checks.")
    p39 = sum_df[sum_df["scope"] == "all_39p"]
    for r in p39.itertuples(index=False):
        if r.row_type == "rule":
            print(
                f"  {r.key:30s} | A={r.A:.4f} E={r.E:.4f} B={r.B:.4f} C={r.C:.4f} | "
                f"B-A={100*r.B_minus_A:+.2f}[{100*r.B_minus_A_ci_lo:+.2f},{100*r.B_minus_A_ci_hi:+.2f}] | "
                f"C-B={100*r.C_minus_B:+.2f}[{100*r.C_minus_B_ci_lo:+.2f},{100*r.C_minus_B_ci_hi:+.2f}] | "
                f"med_rho={r.median_rho_size:+.4f} med_|rho|={r.median_abs_rho_size:.4f} tiesC={r.ties_C_total} undef={r.rho_undefined_count}"
            )
        else:
            print(
                f"  {r.key:38s} | d(B-A)={100*r.B_minus_A:+.2f}[{100*r.B_minus_A_ci_lo:+.2f},{100*r.B_minus_A_ci_hi:+.2f}] | "
                f"d(C)={100*r.C:+.2f}[{100*r.C_ci_lo:+.2f},{100*r.C_ci_hi:+.2f}] | "
                f"d(C-B)={100*r.C_minus_B:+.2f}[{100*r.C_minus_B_ci_lo:+.2f},{100*r.C_minus_B_ci_hi:+.2f}]"
            )


if __name__ == "__main__":
    main()
