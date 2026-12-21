"""Post-hoc exact feature-vector equality audit and sensitivity analyses (v37).

POST-HOC PROTOCOL SPECIFICATION (recorded prior to production generation):
- Status: Post-hoc evaluation-only sensitivity audit on the 75 legacy releases
  (39 parents, 129,962 positive-LOC modules, 15,428 frozen assigned pairs in C).
  Not pre-registered, non-causal, and does not replace primary 39-parent results.
- Feature-equality definition (from external raw 75 tables via features_rebuild.py):
  After filtering to LOC > 0 and applying the original loader's numeric feature
  cleaning (resolve_loc_bug_columns, maybe_repair_nasa_jm1_headers,
  detect_name_col, extract_clean_features), two rows within the same release
  share an anonymous group ID in feature_groups.npz iff their combined
  [LOC, cleaned numeric features] vectors are exact column-by-column equal.
  Raw CSV files are not bundled; features_check.csv records per-release counts
  and SHA-256 digests of the external raw CSVs.
- Integrity and exact-reproduction checks (all 75 releases):
  1. Group IDs & manifest: verify all 75 keys in feature_groups.npz (1D int32),
     row counts n matching modules.npz and features_check.csv, exact
     mixed_groups, mixed_rows, pairs, and identical_pairs counts.
  2. Labels, LOC, caliper, non-reuse, and decomposition agreement (<1e-12).
  3. Pair-by-pair set identity: compare simultaneous Random LR & Target rank
     score ties against identical-feature-vector pairs (idx[pos] == idx[neg])
     across all 15,428 frozen pairs (539/539 exact overlap, 0 discrepancies).
  4. Exact original matcher reproduction: accelerate original_match.py via
     vectorized candidate generation while preserving original ascending row
     order and stable sorting on relative LOC difference; verify exact
     pair-by-pair reproduction (indices and order) of frozen
     stage1_matched_pairs_detail.csv on all 75/75 unfiltered releases, and
     direct exact equality against original_match.build_balanced_pairs on all
     releases with n <= 2,000 (66 unfiltered + 67 filtered S3 releases).
  5. Independent pure-Python verification of per-release counts, directions,
     and win rates across C, S1, S2, and S3.
- Three post-hoc evaluation sensitivities (all predictions frozen, no retraining):
  * S1 (S1_drop_ident): drop only identical-feature-vector pairs
    (idx[pos] == idx[neg]) from frozen matching C.
  * S2 (S2_drop_mixed_end): on frozen matching C, drop any pair where either
    endpoint belongs to a release-wide mixed-label feature group (a group
    containing at least one y == 1 row and at least one y == 0 row in that
    release).
  * S3 (S3_rematch_nomix): remove all rows belonging to release-wide
    mixed-label feature groups from the release candidate pool, re-run the
    verified original matcher on the remaining pool, and map re-matched pair
    indices back to original release row indices.
- Estimands and uncertainty:
  Report retained releases, parents, pair counts, and pair directions (>/=/<),
  per-release and common-support comparisons against original C for ManualDown
  Size, Target mean rank (Rank), Random LR, and LR - Rank, with paired parent
  bootstrap 95% intervals (50,000 replicates, seed 42), and save pair-level
  indices mapped to original row numbers.
- Interpretive boundaries (mandatory):
  1. Target labels y participate in filtering (outcome-dependent selection).
  2. Evaluation-only on frozen target-level scores; no models are retrained.
  3. Exact equality of cleaned static-metric vectors across opposite-labeled
     rows is NOT evidence of mislabeling or duplicate source files.
  4. Training sources and unlabeled target percentile ranks cannot be assumed
     free of mixed-label feature-group rows.

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B features37.py

Inputs (read-only):
  - modules.npz
  - feature_groups.npz
  - features_check.csv
  - original_match.py
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json
  - decomposition.csv

Outputs:
  - features37_pairs.csv
  - features37_releases.csv
  - features37_summary.csv
  - ../generated/features37.tex
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

import original_match as om

SEED = 42
REPS = 50000
PROP_PARENT = "PROMISE/prop"
SLOW_VERIFY_MAX_N = 2000


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def boot_ratio_ci(
    num_by_parent: np.ndarray,
    den_by_parent: np.ndarray,
    seed: int = SEED,
    reps: int = REPS,
) -> tuple[float, float]:
    num = np.asarray(num_by_parent, dtype=np.float64)
    den = np.asarray(den_by_parent, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(len(num), size=(reps, len(num)))
    est = num[ix].sum(axis=1) / den[ix].sum(axis=1)
    lo, hi = np.quantile(est, [0.025, 0.975])
    return float(lo), float(hi)


def build_balanced_pairs_fast(
    loc: np.ndarray,
    y: np.ndarray,
    max_rel_diff: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized candidate-generation acceleration of original_match.build_balanced_pairs.

    Preserves exact ascending original row order for positives/negatives and stable
    sorting on floating-point relative LOC difference.
    """
    loc = np.asarray(loc, dtype=np.float64)
    y = np.asarray(y)
    pos_idx = np.where((y == 1) & (loc > 0))[0]
    neg_idx = np.where((y == 0) & (loc > 0))[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    neg_loc = loc[neg_idx]
    order = np.argsort(neg_loc, kind="mergesort")
    neg_sorted_idx = neg_idx[order]
    neg_sorted_loc = neg_loc[order]

    eq_i: list[np.ndarray] = []
    eq_j: list[np.ndarray] = []
    gt_r: list[np.ndarray] = []
    gt_i: list[np.ndarray] = []
    gt_j: list[np.ndarray] = []
    lt_r: list[np.ndarray] = []
    lt_i: list[np.ndarray] = []
    lt_j: list[np.ndarray] = []

    factor = 1.0 + max_rel_diff
    for i in pos_idx:
        lp = float(loc[i])
        lo_val = min(lp / factor, lp - max_rel_diff) - 1e-9
        hi_val = max(lp * factor, lp + max_rel_diff) + 1e-9
        lo = int(np.searchsorted(neg_sorted_loc, lo_val, side="left"))
        hi = int(np.searchsorted(neg_sorted_loc, hi_val, side="right"))
        if lo >= hi:
            continue
        # Restore ascending original negative row order
        cand_n = np.sort(neg_sorted_idx[lo:hi])
        cand_l = loc[cand_n]
        denom = np.maximum(np.minimum(lp, cand_l), 1.0)
        rel = np.abs(lp - cand_l) / denom
        ok = rel <= max_rel_diff
        if not np.any(ok):
            continue
        cand_n = cand_n[ok]
        cand_l = cand_l[ok]
        rel = rel[ok]

        m_eq = lp == cand_l
        if np.any(m_eq):
            j_eq = cand_n[m_eq]
            eq_i.append(np.full(len(j_eq), i, dtype=np.int64))
            eq_j.append(j_eq)
        m_gt = lp > cand_l
        if np.any(m_gt):
            j_gt = cand_n[m_gt]
            gt_r.append(rel[m_gt])
            gt_i.append(np.full(len(j_gt), i, dtype=np.int64))
            gt_j.append(j_gt)
        m_lt = lp < cand_l
        if np.any(m_lt):
            j_lt = cand_n[m_lt]
            lt_r.append(rel[m_lt])
            lt_i.append(np.full(len(j_lt), i, dtype=np.int64))
            lt_j.append(j_lt)

    used_p = np.zeros(len(loc), dtype=bool)
    used_n = np.zeros(len(loc), dtype=bool)
    p_list: list[int] = []
    n_list: list[int] = []

    if eq_i:
        for i, j in zip(np.concatenate(eq_i).tolist(), np.concatenate(eq_j).tolist()):
            if not used_p[i] and not used_n[j]:
                used_p[i] = True
                used_n[j] = True
                p_list.append(i)
                n_list.append(j)

    if gt_r and lt_r:
        gr = np.concatenate(gt_r)
        gi = np.concatenate(gt_i)
        gj = np.concatenate(gt_j)
        lr_ = np.concatenate(lt_r)
        li = np.concatenate(lt_i)
        lj = np.concatenate(lt_j)
        og = np.argsort(gr, kind="mergesort")
        ol = np.argsort(lr_, kind="mergesort")
        gi_l = gi[og].tolist()
        gj_l = gj[og].tolist()
        li_l = li[ol].tolist()
        lj_l = lj[ol].tolist()
        ig = 0
        il = 0
        ng = len(gi_l)
        nl = len(li_l)
        while True:
            fg_p = -1
            fg_n = -1
            while ig < ng:
                i = gi_l[ig]
                j = gj_l[ig]
                ig += 1
                if not used_p[i] and not used_n[j]:
                    fg_p, fg_n = i, j
                    break
            if fg_p == -1:
                break
            fl_p = -1
            fl_n = -1
            while il < nl:
                i = li_l[il]
                j = lj_l[il]
                il += 1
                if not used_p[i] and not used_n[j] and i != fg_p and j != fg_n:
                    fl_p, fl_n = i, j
                    break
            if fl_p == -1:
                break
            used_p[fg_p] = True
            used_p[fl_p] = True
            used_n[fg_n] = True
            used_n[fl_n] = True
            p_list.append(fg_p)
            n_list.append(fg_n)
            p_list.append(fl_p)
            n_list.append(fl_n)

    if not p_list:
        return np.array([], dtype=int), np.array([], dtype=int)

    p_arr = np.array(p_list, dtype=int)
    n_arr = np.array(n_list, dtype=int)
    om.assert_direction_balance(loc[p_arr], loc[n_arr], max_rel_diff=max_rel_diff, tol=om.PAIR_TOL)
    return p_arr, n_arr


def pure_python_eval_pairs(
    loc_i: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    lr: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    row: dict[str, object],
) -> None:
    """Independent pure-Python loop verification of pair counts, directions, ties, and win rates."""
    seen_p: set[int] = set()
    seen_n: set[int] = set()
    n = len(pos)
    n_ex = n_gt = n_lt = n_both_ties = 0
    wsz = wtr = wlr = 0.0

    def w(a: float, b: float) -> float:
        if a > b:
            return 1.0
        if a < b:
            return 0.0
        return 0.5

    for k in range(n):
        p = int(pos[k])
        q = int(neg[k])
        assert p not in seen_p and q not in seen_n and p != q
        seen_p.add(p)
        seen_n.add(q)
        assert int(y[p]) == 1 and int(y[q]) == 0
        lp = int(loc_i[p])
        ln = int(loc_i[q])
        assert lp > 0 and ln > 0
        hi = lp if lp >= ln else ln
        lo = ln if lp >= ln else lp
        assert 10 * hi <= 11 * lo
        if lp == ln:
            n_ex += 1
        elif lp > ln:
            n_gt += 1
        else:
            n_lt += 1
        wsz += w(float(lp), float(ln))
        tp, tq = float(tr[p]), float(tr[q])
        rp, rq = float(lr[p]), float(lr[q])
        wtr += w(tp, tq)
        wlr += w(rp, rq)
        if tp == tq and rp == rq:
            n_both_ties += 1

    assert seen_p.isdisjoint(seen_n)
    assert n == int(row["pairs"])
    assert n_ex == int(row["n_exact"])
    assert n_gt == int(row["n_pos_longer"])
    assert n_lt == int(row["n_pos_shorter"])
    assert n_both_ties == int(row["both_lr_tr_ties"])
    if n > 0:
        assert abs(wsz / n - float(row["size"])) < 1e-15
        assert abs(wtr / n - float(row["target_rank"])) < 1e-15
        assert abs(wlr / n - float(row["lr"])) < 1e-15


def eval_scheme_release(
    loc_i: np.ndarray,
    tr: np.ndarray,
    lr: np.ndarray,
    idx: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
) -> dict[str, object]:
    n = int(len(pos))
    if n == 0:
        return {
            "retained": 0,
            "pairs": 0,
            "n_pos_longer": 0,
            "n_exact": 0,
            "n_pos_shorter": 0,
            "identical_pairs": 0,
            "both_lr_tr_ties": 0,
            "tr_only_ties": 0,
            "lr_only_ties": 0,
            "size_win_sum": 0.0,
            "tr_win_sum": 0.0,
            "lr_win_sum": 0.0,
            "size": np.nan,
            "target_rank": np.nan,
            "lr": np.nan,
            "lr_minus_tr": np.nan,
        }
    lp = loc_i[pos]
    ln = loc_i[neg]
    sz_d = lp - ln
    tr_d = tr[pos] - tr[neg]
    lr_d = lr[pos] - lr[neg]

    sz_w = 0.5 + 0.5 * np.sign(sz_d)
    tr_w = 0.5 + 0.5 * np.sign(tr_d)
    lr_w = 0.5 + 0.5 * np.sign(lr_d)

    tr_t = tr_d == 0.0
    lr_t = lr_d == 0.0
    return {
        "retained": 1,
        "pairs": n,
        "n_pos_longer": int((lp > ln).sum()),
        "n_exact": int((lp == ln).sum()),
        "n_pos_shorter": int((lp < ln).sum()),
        "identical_pairs": int((idx[pos] == idx[neg]).sum()),
        "both_lr_tr_ties": int((tr_t & lr_t).sum()),
        "tr_only_ties": int((tr_t & ~lr_t).sum()),
        "lr_only_ties": int((~tr_t & lr_t).sum()),
        "size_win_sum": float(sz_w.sum()),
        "tr_win_sum": float(tr_w.sum()),
        "lr_win_sum": float(lr_w.sum()),
        "size": float(sz_w.mean()),
        "target_rank": float(tr_w.mean()),
        "lr": float(lr_w.mean()),
        "lr_minus_tr": float(lr_w.mean() - tr_w.mean()),
    }


def build_tex_table(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Write compact publication-ready LaTeX table generated/features37.tex."""
    eq = summary_df[summary_df["aggregation"] == "equal_parent"].set_index("scheme")

    def fmt_prop_ci(val: float, lo: float, hi: float) -> str:
        return f"{val:.4f} [{lo:.4f}, {hi:.4f}]"

    def fmt_pp_ci(val_prop: float, lo_prop: float, hi_prop: float) -> str:
        return f"{100.0 * val_prop:+.2f} [{100.0 * lo_prop:+.2f}, {100.0 * hi_prop:+.2f}]"

    def level_row(scheme: str, label: str, size_mark: str = "") -> str:
        r = eq.loc[scheme]
        dirs = f"{int(r['n_pos_longer']):,}/{int(r['n_exact']):,}/{int(r['n_pos_shorter']):,}"
        return (
            f"{label} & {int(r['supported_releases'])}/{int(r['supported_parents'])} & "
            f"{int(r['pairs']):,} & {dirs} & "
            f"{r['size']:.4f}{size_mark} & "
            f"{fmt_prop_ci(r['target_rank'], r['target_rank_ci_lo'], r['target_rank_ci_hi'])} & "
            f"{fmt_prop_ci(r['lr'], r['lr_ci_lo'], r['lr_ci_hi'])} & "
            f"{fmt_pp_ci(r['lr_minus_tr'], r['lr_minus_tr_ci_lo'], r['lr_minus_tr_ci_hi'])}\\\\"
        )

    def diff_row(scheme: str, label: str, size_txt: str) -> str:
        r = eq.loc[scheme]
        dp = int(r["pairs"]) - int(eq.loc["assigned_C", "pairs"])
        return (
            f"{label} & {int(r['supported_releases'])}/{int(r['supported_parents'])} & "
            f"{dp:+,} & --- & {size_txt} & "
            f"{fmt_pp_ci(r['diff_vs_C_tr'], r['diff_vs_C_tr_ci_lo'], r['diff_vs_C_tr_ci_hi'])} & "
            f"{fmt_pp_ci(r['diff_vs_C_lr'], r['diff_vs_C_lr_ci_lo'], r['diff_vs_C_lr_ci_hi'])} & "
            f"{fmt_pp_ci(r['diff_vs_C_gap'], r['diff_vs_C_gap_ci_lo'], r['diff_vs_C_gap_ci_hi'])}\\\\"
        )

    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Post-hoc evaluation-only sensitivity to exact cleaned-feature-vector equality and mixed-label feature groups (39 parents, frozen predictions).}",
        r"\label{t:features37}\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
        r"Sensitivity / Contrast vs.\ $C$ & Rel/Par & Pairs & Dir ($>$/$=$/$<$) & Size & Rank (95\% CI) & Random LR (95\% CI) & $\Delta$ (pp, 95\% CI)\\\midrule",
        level_row("assigned_C", r"Original assigned $C$"),
        level_row("S1_drop_ident", r"S1: Drop identical pairs"),
        level_row("S2_drop_mixed_end", r"S2: Drop mixed endpoints", r"$^{\ast}$"),
        level_row("S3_rematch_nomix", r"S3: Drop mixed \& rematch"),
        r"\midrule",
        diff_row("S1_drop_ident", r"S1 ${}-{}$ $C$ (pp, 39 par.)", "0.00"),
        diff_row("S2_drop_mixed_end", r"S2 ${}-{}$ $C$ (pp, 39 par.)", r"$-0.00^{\ast}$"),
        diff_row("S3_rematch_nomix", r"S3 ${}-{}$ $C$ (pp, 39 par.)", "0.00"),
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Post-hoc, label-dependent, evaluation-only sensitivities (not bounds) on frozen predictions with no retraining; all 75 releases and 39 parents remain supported with zero simultaneous ties remaining (539 in $C$). "
        r"Equal-release parent means use unadjusted paired 39-parent bootstrap 95\% CIs (50,000 replicates, seed 42); $\Delta$ is Random LR minus Rank. "
        r"S3 removes all 14,436 rows in 2,999 release-wide mixed-label exact-feature groups before rerunning the original matcher. "
        r"$^{\ast}$In S2, 9 releases lose exact directional balance (39-parent Size $.499993$, vs.\ $C$ $-0.001$ pp); $-0.00$ in S2${}-{}$$C$ Rank denotes $-0.00003$ pp (spanning zero). "
        r"Identical cleaned static metrics across opposite labels do not prove mislabeling or duplicate files, and training sources are not assumed free of mixed-label rows.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    base = Path(__file__).resolve().parent

    # Load read-only bundled inputs
    M = np.load(base / "modules.npz")
    fg = np.load(base / "feature_groups.npz")
    fc = pd.read_csv(base / "features_check.csv").set_index("target")
    pm = json.loads(
        (base / "inputs/p04/p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8")
    )["corrected_parent_mapping"]
    frozen = pd.read_csv(
        base / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv",
        float_precision="round_trip",
    )
    decomp = pd.read_csv(base / "decomposition.csv", usecols=["target", "parent", "model", "C"])
    decomp_map = decomp.set_index(["target", "model"])["C"].to_dict()

    assert len(pm) == 75 and len(set(pm.values())) == 39
    assert len(fc) == 75 and len(fg.files) == 75 and set(fg.files) == set(fc.index) == set(pm.keys())
    assert len(frozen) == 15428

    rel_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []

    tot_ident = 0
    tot_both_ties = 0
    tot_ident_and_tie = 0
    tot_ident_not_tie = 0
    tot_tie_not_ident = 0
    unfiltered_slow_checked = 0
    s3_slow_checked = 0

    for (fam, pr), g in frozen.groupby(["family", "project"], sort=True):
        key = f"{fam}/{pr}"
        parent = pm[key]

        idx = fg[key].ravel()
        assert idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer), key
        loc_raw = M[f"{key}/ManualDown_Size"].ravel()
        assert np.all(np.isfinite(loc_raw)) and np.all(loc_raw == np.floor(loc_raw)), key
        loc_i = loc_raw.astype(np.int64)
        loc_f = loc_raw.astype(np.float64)
        y = M[f"{key}/y"].ravel()
        tr = M[f"{key}/TargetOnly_MeanRank"].ravel().astype(np.float64)
        lr = M[f"{key}/HDP_Random_LR"].ravel().astype(np.float64)
        assert np.all(np.isfinite(tr)) and np.all(np.isfinite(lr)), key

        u0 = g["pos_row_idx"].to_numpy(dtype=np.int64)
        v0 = g["neg_row_idx"].to_numpy(dtype=np.int64)
        pid0 = g["pair_id"].astype(str).to_numpy()
        csv_lp = g["loc_pos"].to_numpy(dtype=np.int64)
        csv_ln = g["loc_neg"].to_numpy(dtype=np.int64)

        # 1. Verify group IDs, labels, LOC, caliper, non-reuse, and manifest counts
        fcr = fc.loc[key]
        assert len(idx) == len(y) == len(loc_i) == int(fcr["n"]), key
        assert np.all(y[u0] == 1) and np.all(y[v0] == 0), key
        assert np.array_equal(loc_i[u0], csv_lp) and np.array_equal(loc_i[v0], csv_ln), key
        assert np.all(loc_i[u0] > 0) and np.all(loc_i[v0] > 0), key
        assert np.all(10 * np.maximum(loc_i[u0], loc_i[v0]) <= 11 * np.minimum(loc_i[u0], loc_i[v0])), key
        assert len(np.unique(u0)) == len(u0) and len(np.unique(v0)) == len(v0), key
        assert set(u0.tolist()).isdisjoint(set(v0.tolist())), key

        mix = np.intersect1d(idx[y == 1], idx[y == 0])
        in_mix = np.isin(idx, mix)
        ident = idx[u0] == idx[v0]
        assert len(mix) == int(fcr["mixed_groups"]), key
        assert int(in_mix.sum()) == int(fcr["mixed_rows"]), key
        assert len(u0) == int(fcr["pairs"]), key
        assert int(ident.sum()) == int(fcr["identical_pairs"]), key
        # Every identical-vector pair must lie in a mixed-label group and have exact equal LOC
        assert np.all(in_mix[u0[ident]]) and np.all(in_mix[v0[ident]]), key
        assert np.all(loc_i[u0[ident]] == loc_i[v0[ident]]), key

        # 2. Pair-by-pair set comparison: simultaneous LR & Rank ties vs identical feature vectors
        tr_tie = tr[u0] == tr[v0]
        lr_tie = lr[u0] == lr[v0]
        both_tie = tr_tie & lr_tie
        assert np.array_equal(tr_tie, lr_tie), key
        assert np.array_equal(ident, both_tie), f"Set mismatch between identical vectors and simultaneous ties on {key}"
        tot_ident += int(ident.sum())
        tot_both_ties += int(both_tie.sum())
        tot_ident_and_tie += int((ident & both_tie).sum())
        tot_ident_not_tie += int((ident & ~both_tie).sum())
        tot_tie_not_ident += int((~ident & both_tie).sum())

        # 3. Verify unfiltered exact pair-by-pair reproduction of frozen matching C
        p_rep, n_rep = build_balanced_pairs_fast(loc_f, y)
        assert np.array_equal(p_rep, u0) and np.array_equal(n_rep, v0), f"Unfiltered reproduction mismatch on {key}"
        if len(y) <= SLOW_VERIFY_MAX_N:
            p_orig_fn, n_orig_fn = om.build_balanced_pairs(loc_f, y)
            assert np.array_equal(p_rep, p_orig_fn) and np.array_equal(n_rep, n_orig_fn), key
            unfiltered_slow_checked += 1

        # 4. Build S1, S2, S3 (frozen predictions, no retraining)
        # S1: drop identical-feature-vector pairs from frozen C
        m1 = ~ident
        u1, v1, pid1 = u0[m1], v0[m1], pid0[m1]
        # S2: drop frozen C pairs where either endpoint belongs to a release-wide mixed-label group
        m2 = (~in_mix[u0]) & (~in_mix[v0])
        u2, v2, pid2 = u0[m2], v0[m2], pid0[m2]
        # S3: remove all rows in release-wide mixed-label groups from candidate pool, rematch, map back
        keep_rows = np.where(~in_mix)[0]
        p_sub, n_sub = build_balanced_pairs_fast(loc_f[keep_rows], y[keep_rows])
        if len(keep_rows) <= SLOW_VERIFY_MAX_N:
            p_sub_orig, n_sub_orig = om.build_balanced_pairs(loc_f[keep_rows], y[keep_rows])
            assert np.array_equal(p_sub, p_sub_orig) and np.array_equal(n_sub, n_sub_orig), key
            s3_slow_checked += 1
        u3 = keep_rows[p_sub].astype(np.int64)
        v3 = keep_rows[n_sub].astype(np.int64)
        if len(u3) > 0:
            assert np.all(y[u3] == 1) and np.all(y[v3] == 0), key
            assert np.all(~in_mix[u3]) and np.all(~in_mix[v3]), key
            assert np.all(idx[u3] != idx[v3]), key
            assert len(np.unique(u3)) == len(u3) and len(np.unique(v3)) == len(v3), key
            assert set(u3.tolist()).isdisjoint(set(v3.tolist())), key
            assert np.all(10 * np.maximum(loc_i[u3], loc_i[v3]) <= 11 * np.minimum(loc_i[u3], loc_i[v3])), key

        c_eval = eval_scheme_release(loc_i, tr, lr, idx, u0, v0)
        # Cross-check C against decomposition.csv (< 1e-12)
        assert abs(float(c_eval["size"]) - decomp_map[(key, "ManualDown_Size")]) < 1e-12
        assert abs(float(c_eval["target_rank"]) - decomp_map[(key, "TargetOnly_MeanRank")]) < 1e-12
        assert abs(float(c_eval["lr"]) - decomp_map[(key, "HDP_Random_LR")]) < 1e-12

        schemes = [
            ("assigned_C", u0, v0, pid0, c_eval),
            ("S1_drop_ident", u1, v1, pid1, eval_scheme_release(loc_i, tr, lr, idx, u1, v1)),
            ("S2_drop_mixed_end", u2, v2, pid2, eval_scheme_release(loc_i, tr, lr, idx, u2, v2)),
            ("S3_rematch_nomix", u3, v3, np.full(len(u3), "", dtype=object), eval_scheme_release(loc_i, tr, lr, idx, u3, v3)),
        ]

        mixed_pos = int((in_mix & (y == 1)).sum())
        mixed_neg = int((in_mix & (y == 0)).sum())

        for sc_name, u_sc, v_sc, opid_sc, ev_sc in schemes:
            pure_python_eval_pairs(loc_i, y, tr, lr, u_sc, v_sc, ev_sc)
            if sc_name in ("assigned_C", "S1_drop_ident", "S3_rematch_nomix") and int(ev_sc["pairs"]) > 0:
                assert int(ev_sc["n_pos_longer"]) == int(ev_sc["n_pos_shorter"]), (sc_name, key)
                assert abs(float(ev_sc["size"]) - 0.5) < 1e-15, (sc_name, key)
            if sc_name != "assigned_C":
                assert int(ev_sc["identical_pairs"]) == 0 and int(ev_sc["both_lr_tr_ties"]) == 0, (sc_name, key)

            rel_rows.append(
                {
                    "scheme": sc_name,
                    "target": key,
                    "parent": parent,
                    "is_prop": int(parent == PROP_PARENT),
                    "n_modules": int(len(y)),
                    "feature_width": int(fcr["width"]),
                    "mixed_groups": int(len(mix)),
                    "mixed_rows": int(in_mix.sum()),
                    "mixed_pos_rows": mixed_pos,
                    "mixed_neg_rows": mixed_neg,
                    "orig_pairs": int(len(u0)),
                    "orig_identical_pairs": int(ident.sum()),
                    **ev_sc,
                    "delta_vs_C_pairs": int(ev_sc["pairs"]) - int(c_eval["pairs"]),
                    "delta_vs_C_size": float(ev_sc["size"]) - float(c_eval["size"]) if ev_sc["retained"] else np.nan,
                    "delta_vs_C_tr": float(ev_sc["target_rank"]) - float(c_eval["target_rank"]) if ev_sc["retained"] else np.nan,
                    "delta_vs_C_lr": float(ev_sc["lr"]) - float(c_eval["lr"]) if ev_sc["retained"] else np.nan,
                    "delta_vs_C_gap": float(ev_sc["lr_minus_tr"]) - float(c_eval["lr_minus_tr"]) if ev_sc["retained"] else np.nan,
                }
            )

            # Save pair-level indices for all three sensitivities (mapped to original row numbers)
            if sc_name != "assigned_C":
                lp_sc = loc_i[u_sc]
                ln_sc = loc_i[v_sc]
                dirs_sc = np.sign(lp_sc - ln_sc).astype(np.int64)
                pg_sc = idx[u_sc]
                ng_sc = idx[v_sc]
                for local_pid in range(len(u_sc)):
                    pair_rows.append(
                        {
                            "scheme": sc_name,
                            "target": key,
                            "parent": parent,
                            "pair_idx": local_pid,
                            "pos_row_idx": int(u_sc[local_pid]),
                            "neg_row_idx": int(v_sc[local_pid]),
                            "loc_pos": int(lp_sc[local_pid]),
                            "loc_neg": int(ln_sc[local_pid]),
                            "direction": int(dirs_sc[local_pid]),
                            "pos_group": int(pg_sc[local_pid]),
                            "neg_group": int(ng_sc[local_pid]),
                            "orig_pair_id": str(opid_sc[local_pid]),
                        }
                    )

    assert tot_ident == 539 and tot_both_ties == 539
    assert tot_ident_and_tie == 539 and tot_ident_not_tie == 0 and tot_tie_not_ident == 0

    rel_df = pd.DataFrame(rel_rows)
    pairs_df = pd.DataFrame(pair_rows)
    assert len(rel_df) == 75 * 4

    rel_df.to_csv(base / "features37_releases.csv", index=False)
    pairs_df.to_csv(base / "features37_pairs.csv", index=False)

    # Summarize across equal_parent (primary common-support vs C), equal_release, pair_weighted, and equal_parent_noprop
    c_rel = rel_df[rel_df["scheme"] == "assigned_C"].set_index("target")
    scheme_meta = [
        ("assigned_C", "Original assigned C"),
        ("S1_drop_ident", "S1: Drop identical-vector pairs"),
        ("S2_drop_mixed_end", "S2: Drop mixed-group endpoints"),
        ("S3_rematch_nomix", "S3: Drop mixed rows & rematch"),
    ]
    summary_rows: list[dict[str, object]] = []

    def add_equal_parent_rows(agg_name: str, drop_prop: bool) -> None:
        for sc_name, sc_label in scheme_meta:
            sub = rel_df[(rel_df["scheme"] == sc_name) & (rel_df["retained"] == 1)].copy()
            if drop_prop:
                sub = sub[sub["is_prop"] == 0]
            c_sub = c_rel.loc[sub["target"]].reset_index()

            par = sub.groupby("parent", sort=True)[["size", "target_rank", "lr", "lr_minus_tr"]].mean()
            c_par = c_sub.groupby("parent", sort=True)[["size", "target_rank", "lr", "lr_minus_tr"]].mean()
            assert list(par.index) == list(c_par.index)

            sz = par["size"].to_numpy(dtype=np.float64)
            tr_v = par["target_rank"].to_numpy(dtype=np.float64)
            lr_v = par["lr"].to_numpy(dtype=np.float64)
            gap_v = par["lr_minus_tr"].to_numpy(dtype=np.float64)

            d_sz = (par["size"] - c_par["size"]).to_numpy(dtype=np.float64)
            d_tr = (par["target_rank"] - c_par["target_rank"]).to_numpy(dtype=np.float64)
            d_lr = (par["lr"] - c_par["lr"]).to_numpy(dtype=np.float64)
            d_gap = (par["lr_minus_tr"] - c_par["lr_minus_tr"]).to_numpy(dtype=np.float64)

            sz_lo, sz_hi = boot_ci(sz)
            tr_lo, tr_hi = boot_ci(tr_v)
            lr_lo, lr_hi = boot_ci(lr_v)
            g_lo, g_hi = boot_ci(gap_v)
            dsz_lo, dsz_hi = boot_ci(d_sz)
            dtr_lo, dtr_hi = boot_ci(d_tr)
            dlr_lo, dlr_hi = boot_ci(d_lr)
            dg_lo, dg_hi = boot_ci(d_gap)

            summary_rows.append(
                {
                    "aggregation": agg_name,
                    "scheme": sc_name,
                    "label": sc_label,
                    "supported_releases": int(len(sub)),
                    "supported_parents": int(len(par)),
                    "pairs": int(sub["pairs"].sum()),
                    "n_pos_longer": int(sub["n_pos_longer"].sum()),
                    "n_exact": int(sub["n_exact"].sum()),
                    "n_pos_shorter": int(sub["n_pos_shorter"].sum()),
                    "identical_pairs": int(sub["identical_pairs"].sum()),
                    "both_lr_tr_ties": int(sub["both_lr_tr_ties"].sum()),
                    "unbalanced_releases": int((sub["n_pos_longer"] != sub["n_pos_shorter"]).sum()),
                    "size": float(sz.mean()),
                    "size_ci_lo": sz_lo,
                    "size_ci_hi": sz_hi,
                    "target_rank": float(tr_v.mean()),
                    "target_rank_ci_lo": tr_lo,
                    "target_rank_ci_hi": tr_hi,
                    "lr": float(lr_v.mean()),
                    "lr_ci_lo": lr_lo,
                    "lr_ci_hi": lr_hi,
                    "lr_minus_tr": float(gap_v.mean()),
                    "lr_minus_tr_ci_lo": g_lo,
                    "lr_minus_tr_ci_hi": g_hi,
                    "diff_vs_C_size": float(d_sz.mean()),
                    "diff_vs_C_size_ci_lo": dsz_lo,
                    "diff_vs_C_size_ci_hi": dsz_hi,
                    "diff_vs_C_tr": float(d_tr.mean()),
                    "diff_vs_C_tr_ci_lo": dtr_lo,
                    "diff_vs_C_tr_ci_hi": dtr_hi,
                    "diff_vs_C_lr": float(d_lr.mean()),
                    "diff_vs_C_lr_ci_lo": dlr_lo,
                    "diff_vs_C_lr_ci_hi": dlr_hi,
                    "diff_vs_C_gap": float(d_gap.mean()),
                    "diff_vs_C_gap_ci_lo": dg_lo,
                    "diff_vs_C_gap_ci_hi": dg_hi,
                }
            )

    def add_cluster_ratio_rows(agg_name: str, weight_mode: str) -> None:
        for sc_name, sc_label in scheme_meta:
            sub = rel_df[(rel_df["scheme"] == sc_name) & (rel_df["retained"] == 1)].copy()
            c_sub = c_rel.loc[sub["target"]].reset_index()

            if weight_mode == "release":
                wt_s = np.ones(len(sub), dtype=np.float64)
                wt_c = np.ones(len(c_sub), dtype=np.float64)
            elif weight_mode == "pair":
                wt_s = sub["pairs"].to_numpy(dtype=np.float64)
                wt_c = c_sub["pairs"].to_numpy(dtype=np.float64)
            else:
                raise ValueError(weight_mode)

            sub = sub.assign(_w=wt_s)
            c_sub = c_sub.assign(_w=wt_c)
            for col in ("size", "target_rank", "lr", "lr_minus_tr"):
                sub[f"_w_{col}"] = sub[col] * sub["_w"]
                c_sub[f"_w_{col}"] = c_sub[col] * c_sub["_w"]

            gs = sub.groupby("parent", sort=True)[["_w", "_w_size", "_w_target_rank", "_w_lr", "_w_lr_minus_tr"]].sum()
            gc = c_sub.groupby("parent", sort=True)[["_w", "_w_size", "_w_target_rank", "_w_lr", "_w_lr_minus_tr"]].sum()
            assert list(gs.index) == list(gc.index)

            den_s = gs["_w"].to_numpy(dtype=np.float64)
            den_c = gc["_w"].to_numpy(dtype=np.float64)
            rng = np.random.default_rng(SEED)
            ix = rng.integers(len(den_s), size=(REPS, len(den_s)))

            vals = {}
            for col in ("size", "target_rank", "lr", "lr_minus_tr"):
                num_s = gs[f"_w_{col}"].to_numpy(dtype=np.float64)
                num_c = gc[f"_w_{col}"].to_numpy(dtype=np.float64)
                est_s = float(num_s.sum() / den_s.sum())
                est_c = float(num_c.sum() / den_c.sum())
                bs_s = num_s[ix].sum(axis=1) / den_s[ix].sum(axis=1)
                bs_c = num_c[ix].sum(axis=1) / den_c[ix].sum(axis=1)
                lo_s, hi_s = np.quantile(bs_s, [0.025, 0.975])
                lo_d, hi_d = np.quantile(bs_s - bs_c, [0.025, 0.975])
                vals[col] = (est_s, float(lo_s), float(hi_s), est_s - est_c, float(lo_d), float(hi_d))

            summary_rows.append(
                {
                    "aggregation": agg_name,
                    "scheme": sc_name,
                    "label": sc_label,
                    "supported_releases": int(len(sub)),
                    "supported_parents": int(len(gs)),
                    "pairs": int(sub["pairs"].sum()),
                    "n_pos_longer": int(sub["n_pos_longer"].sum()),
                    "n_exact": int(sub["n_exact"].sum()),
                    "n_pos_shorter": int(sub["n_pos_shorter"].sum()),
                    "identical_pairs": int(sub["identical_pairs"].sum()),
                    "both_lr_tr_ties": int(sub["both_lr_tr_ties"].sum()),
                    "unbalanced_releases": int((sub["n_pos_longer"] != sub["n_pos_shorter"]).sum()),
                    "size": vals["size"][0],
                    "size_ci_lo": vals["size"][1],
                    "size_ci_hi": vals["size"][2],
                    "target_rank": vals["target_rank"][0],
                    "target_rank_ci_lo": vals["target_rank"][1],
                    "target_rank_ci_hi": vals["target_rank"][2],
                    "lr": vals["lr"][0],
                    "lr_ci_lo": vals["lr"][1],
                    "lr_ci_hi": vals["lr"][2],
                    "lr_minus_tr": vals["lr_minus_tr"][0],
                    "lr_minus_tr_ci_lo": vals["lr_minus_tr"][1],
                    "lr_minus_tr_ci_hi": vals["lr_minus_tr"][2],
                    "diff_vs_C_size": vals["size"][3],
                    "diff_vs_C_size_ci_lo": vals["size"][4],
                    "diff_vs_C_size_ci_hi": vals["size"][5],
                    "diff_vs_C_tr": vals["target_rank"][3],
                    "diff_vs_C_tr_ci_lo": vals["target_rank"][4],
                    "diff_vs_C_tr_ci_hi": vals["target_rank"][5],
                    "diff_vs_C_lr": vals["lr"][3],
                    "diff_vs_C_lr_ci_lo": vals["lr"][4],
                    "diff_vs_C_lr_ci_hi": vals["lr"][5],
                    "diff_vs_C_gap": vals["lr_minus_tr"][3],
                    "diff_vs_C_gap_ci_lo": vals["lr_minus_tr"][4],
                    "diff_vs_C_gap_ci_hi": vals["lr_minus_tr"][5],
                }
            )

    add_equal_parent_rows("equal_parent", drop_prop=False)
    add_cluster_ratio_rows("equal_release", weight_mode="release")
    add_cluster_ratio_rows("pair_weighted", weight_mode="pair")
    add_equal_parent_rows("equal_parent_noprop", drop_prop=True)

    sum_df = pd.DataFrame(summary_rows)
    assert len(sum_df) == 16
    sum_df.to_csv(base / "features37_summary.csv", index=False)

    build_tex_table(sum_df, base.parent / "generated/features37.tex")

    print(
        f"Verified 75/75 releases: group IDs, features_check.csv manifest, exact 539/539 set identity "
        f"(identical vectors == simultaneous LR & Rank ties), 75/75 unfiltered exact matcher reproduction "
        f"(direct original_match.py cross-check: {unfiltered_slow_checked} unfiltered, {s3_slow_checked} S3), "
        f"and pure-Python loop checks."
    )
    print(f"Saved {len(pairs_df):,} pair rows -> features37_pairs.csv, {len(rel_df)} release rows -> features37_releases.csv.")
    eq_view = sum_df[sum_df["aggregation"] == "equal_parent"][
        [
            "scheme",
            "supported_releases",
            "supported_parents",
            "pairs",
            "n_pos_longer",
            "n_exact",
            "n_pos_shorter",
            "size",
            "target_rank",
            "lr",
            "lr_minus_tr",
            "diff_vs_C_tr",
            "diff_vs_C_lr",
            "diff_vs_C_gap",
        ]
    ]
    print("\nEqual-parent summary (39 parents):")
    print(eq_view.to_string(index=False))


if __name__ == "__main__":
    main()
