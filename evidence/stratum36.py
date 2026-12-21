"""Post-hoc exact-LOC vs. non-exact-LOC stratification of assigned matching C (v36).

POST-HOC PROTOCOL SPECIFICATION (recorded prior to production generation):
- Status: Post-hoc descriptive decomposition of the 15,428 frozen disjoint
  one-to-one assigned pairs in C (addresses Claude P1-4 and GPT M2). Not
  pre-registered, non-causal, and does not replace primary 39-parent results.
- Distinction from Table V exact_edges: Table V (weighting24.py) evaluates all
  906,833 feasible exact-length edges across 74 releases / 38 parents (allowing
  module reuse across edges and dropping 4,634 eligible positives). Here we
  strictly partition the 15,428 disjoint one-to-one assigned pairs in C into
  exact-LOC (loc_pos == loc_neg; 12,162 pairs) and non-exact-LOC (loc_pos !=
  loc_neg within 10*max <= 11*min; 3,266 pairs) without reusing any module.
- Per-release integrity checks (all 75 releases):
  1. Labels: y[pos_row_idx] == 1 and y[neg_row_idx] == 0.
  2. LOC: finite positive integers matching stage1_matched_pairs_detail.csv and
     satisfying 10*max(loc_pos, loc_neg) <= 11*min(loc_pos, loc_neg).
  3. Direction: per-release directional balance n(loc_pos > loc_neg) ==
     n(loc_pos < loc_neg), guaranteeing Size == 0.5000 in every release and
     in both strata.
  4. Non-reuse: unique pos_row_idx, unique neg_row_idx, and disjoint pos/neg
     index sets within every release.
  5. Cross-check: overall assigned C reproduces decomposition.csv within 1e-12
     for Size, TargetOnly_MeanRank, and HDP_Random_LR on all 75 releases; all
     stratum win rates and tie counts verified independently via pure-Python loop.
- Estimands and uncertainty:
  1. Pair-weighted (pair-equal) win rates (ties = 0.5), tie counts, and
     LR - Rank separately for exact-LOC and non-exact-LOC pairs across all
     supported releases, plus sensitivity excluding PROMISE/prop.
  2. Common-support hierarchical aggregation: restrict to releases supported in
     BOTH strata (n_exact > 0 and n_nonexact > 0 -> 73 releases, 37 parents,
     15,425 pairs; excluding SOFTLAB/ar3 [1 exact, 0 non-exact] and SOFTLAB/ar5
     [0 exact, 2 non-exact]). Within each release compute stratum win rates,
     average equally across releases within parent, then equally across parents;
     report paired parent bootstrap 95% CIs (50,000 replicates, seed 42) for
     both strata and for Non-exact minus Exact (and repeat excluding PROMISE/prop:
     67 releases, 36 parents, 6,961 pairs).
  3. Simultaneous LR & Rank ties: exact count and release/parent distribution
     (and PROMISE/prop share), strictly refraining from inferring duplicate
     underlying feature vectors from tied target-level scores.

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B stratum36.py

Inputs (read-only):
  - modules.npz
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json
  - decomposition.csv

Outputs:
  - stratum36_releases.csv
  - stratum36_summary.csv
  - ../generated/stratum36.tex
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
REPS = 50000
PROP_PARENT = "PROMISE/prop"

MODELS = [
    ("ManualDown_Size", "size", "Size"),
    ("TargetOnly_MeanRank", "target_rank", "Target rank"),
    ("HDP_Random_LR", "lr", "Random LR"),
]


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def pure_python_verify_release(
    loc_i: np.ndarray,
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    row: dict[str, object],
) -> None:
    """Independent pure-Python loop verification of every count, win rate, and tie count."""
    n = len(pos_idx)
    seen_p: set[int] = set()
    seen_n: set[int] = set()

    def win_val(a: float, b: float) -> float:
        if a > b:
            return 1.0
        if a < b:
            return 0.0
        return 0.5

    cnt = {"exact": 0, "nonexact": 0}
    wsum = {
        "exact": {"size": 0.0, "target_rank": 0.0, "lr": 0.0},
        "nonexact": {"size": 0.0, "target_rank": 0.0, "lr": 0.0},
    }
    ties = {
        "exact": {"size": 0, "target_rank": 0, "lr": 0, "both": 0, "tr_only": 0, "lr_only": 0},
        "nonexact": {"size": 0, "target_rank": 0, "lr": 0, "both": 0, "tr_only": 0, "lr_only": 0},
    }
    n_gt = 0
    n_lt = 0

    for k in range(n):
        p = int(pos_idx[k])
        q = int(neg_idx[k])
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
        if lp > ln:
            n_gt += 1
        elif lp < ln:
            n_lt += 1
        st = "exact" if lp == ln else "nonexact"
        cnt[st] += 1
        sz_t = float(scores["size"][p]) == float(scores["size"][q])
        tr_t = float(scores["target_rank"][p]) == float(scores["target_rank"][q])
        lr_t = float(scores["lr"][p]) == float(scores["lr"][q])
        if sz_t:
            ties[st]["size"] += 1
        if tr_t:
            ties[st]["target_rank"] += 1
        if lr_t:
            ties[st]["lr"] += 1
        if tr_t and lr_t:
            ties[st]["both"] += 1
        elif tr_t and not lr_t:
            ties[st]["tr_only"] += 1
        elif lr_t and not tr_t:
            ties[st]["lr_only"] += 1
        for col in ("size", "target_rank", "lr"):
            wsum[st][col] += win_val(float(scores[col][p]), float(scores[col][q]))

    assert seen_p.isdisjoint(seen_n)
    assert n_gt == n_lt == int(row["n_pos_longer"]) == int(row["n_pos_shorter"])
    assert cnt["exact"] == int(row["n_exact"]) and cnt["nonexact"] == int(row["n_nonexact"])

    for st in ("exact", "nonexact"):
        assert ties[st]["size"] == int(row[f"{st}_size_ties"])
        assert ties[st]["target_rank"] == int(row[f"{st}_tr_ties"])
        assert ties[st]["lr"] == int(row[f"{st}_lr_ties"])
        assert ties[st]["both"] == int(row[f"{st}_both_lr_tr_ties"])
        assert ties[st]["tr_only"] == int(row[f"{st}_tr_only_ties"])
        assert ties[st]["lr_only"] == int(row[f"{st}_lr_only_ties"])
        if cnt[st] > 0:
            for col in ("size", "target_rank", "lr"):
                assert abs(wsum[st][col] / cnt[st] - float(row[f"{st}_{col}"])) < 1e-15


def build_tex_table(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Write compact publication-ready LaTeX table generated/stratum36.tex."""
    s = summary_df.set_index("key")

    def fmt_prop(val: float) -> str:
        return f"{val:.4f}"

    def fmt_prop_ci(val: float, lo: float, hi: float) -> str:
        return f"{val:.4f} [{lo:.4f}, {hi:.4f}]"

    def fmt_pp(val_prop: float) -> str:
        return "0.00" if abs(val_prop) < 1e-12 else f"{100.0 * val_prop:+.2f}"

    def fmt_pp_ci(val_prop: float, lo_prop: float, hi_prop: float) -> str:
        return f"{100.0 * val_prop:+.2f} [{100.0 * lo_prop:+.2f}, {100.0 * hi_prop:+.2f}]"

    def row_pair(key: str, label: str) -> str:
        r = s.loc[key]
        return (
            f"{label} & {int(r['pairs']):,} & {int(r['supported_releases'])} / {int(r['supported_parents'])} & "
            f"{int(r['both_lr_tr_ties'])} & {fmt_prop(r['size'])} & "
            f"{fmt_prop(r['target_rank'])} & {fmt_prop(r['lr'])} & "
            f"{fmt_pp(r['lr_minus_tr'])}\\\\"
        )

    def row_parent(key: str, label: str) -> str:
        r = s.loc[key]
        return (
            f"{label} & {int(r['pairs']):,} & {int(r['supported_releases'])} / {int(r['supported_parents'])} & "
            f"{int(r['both_lr_tr_ties'])} & {fmt_prop(r['size'])} & "
            f"{fmt_prop_ci(r['target_rank'], r['target_rank_ci_lo'], r['target_rank_ci_hi'])} & "
            f"{fmt_prop_ci(r['lr'], r['lr_ci_lo'], r['lr_ci_hi'])} & "
            f"{fmt_pp_ci(r['lr_minus_tr'], r['lr_minus_tr_ci_lo'], r['lr_minus_tr_ci_hi'])}\\\\"
        )

    def row_diff(key: str, label: str) -> str:
        r = s.loc[key]
        return (
            f"{label} & {int(r['pairs']):,} & {int(r['supported_releases'])} / {int(r['supported_parents'])} & "
            f"--- & {fmt_pp(r['size'])} & "
            f"{fmt_pp_ci(r['target_rank'], r['target_rank_ci_lo'], r['target_rank_ci_hi'])} & "
            f"{fmt_pp_ci(r['lr'], r['lr_ci_lo'], r['lr_ci_hi'])} & "
            f"{fmt_pp_ci(r['lr_minus_tr'], r['lr_minus_tr_ci_lo'], r['lr_minus_tr_ci_hi'])}\\\\"
        )

    lines = [
        r"\begin{table*}[tp]\centering",
        r"\caption{Post-hoc stratification of assigned matching $C$ (15,428 disjoint pairs) into exact-LOC versus non-exact-LOC pairs.}",
        r"\label{t:stratum36}\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
        r"Aggregation / Stratum & Pairs & Rel / Par & Ties & Size & Rank (95\% CI) & Random LR (95\% CI) & $\Delta$ (pp, 95\% CI)\\\midrule",
        row_pair("pair_all_exact", "Exact LOC (pair-wt., all)"),
        row_pair("pair_all_nonexact", "Non-exact LOC (pair-wt., all)"),
        row_pair("pair_noprop_exact", r"Exact LOC (pair-wt., no \emph{prop})"),
        row_pair("pair_noprop_nonexact", r"Non-exact LOC (pair-wt., no \emph{prop})"),
        r"\midrule",
        row_parent("common_parent_exact", "Exact LOC (common, 37 par.)"),
        row_parent("common_parent_nonexact", "Non-exact LOC (common, 37 par.)"),
        row_diff("common_parent_ne_minus_ex", r"Non-exact ${}-{}$ exact (pp, 37 par.)"),
        r"\midrule",
        row_parent("common_parent_noprop_exact", r"Exact LOC (common, no \emph{prop})"),
        row_parent("common_parent_noprop_nonexact", r"Non-exact LOC (common, no \emph{prop})"),
        row_diff("common_parent_noprop_ne_minus_ex", r"Non-exact ${}-{}$ exact (pp, no \emph{prop})"),
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Post-hoc partition of the 15,428 disjoint pairs in $C$ (distinct from Table~\ref{t:protocol_weights}'s 906,833 reusable exact-length edges). "
        r"Per-release directional balance ($n_{>} = n_{<}$) fixes ManualDown Size at $0.5000$ in both strata ($0.00$ pp difference). "
        r"The top block weights pairs equally; lower blocks use common-support equal-release parent means (excluding SOFTLAB/ar3 [1 exact] and ar5 [2 non-exact]) with unadjusted paired parent bootstrap 95\% CIs (50,000 replicates, seed 42). "
        r"Difference rows report all performance columns in percentage points (pp); $\Delta$ is Random LR minus Rank, and Ties counts simultaneous LR \& Rank exact ties (identical to each rule's tie count; Table~\ref{t:features37}).\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    base = Path(__file__).resolve().parent

    # Load frozen inputs (read-only)
    M = np.load(base / "modules.npz")
    pm = json.loads(
        (base / "inputs/p04/p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8")
    )["corrected_parent_mapping"]
    t = pd.read_csv(
        base / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv",
        float_precision="round_trip",
    )
    decomp = pd.read_csv(base / "decomposition.csv", usecols=["target", "parent", "model", "C"])
    decomp_map = decomp.set_index(["target", "model"])["C"].to_dict()

    assert len(pm) == 75 and len(set(pm.values())) == 39
    assert len(t) == 15428

    rel_rows: list[dict[str, object]] = []
    # Also track pair-level exact/nonexact pools for exact checks
    for (fam, pr), g in t.groupby(["family", "project"], sort=True):
        key = f"{fam}/{pr}"
        parent = pm[key]

        loc_raw = M[f"{key}/ManualDown_Size"].ravel()
        assert np.all(np.isfinite(loc_raw)) and np.all(loc_raw == np.floor(loc_raw)), key
        loc_i = loc_raw.astype(np.int64)
        y = M[f"{key}/y"].ravel()

        scores: dict[str, np.ndarray] = {}
        for m_key, col, _ in MODELS:
            arr = M[f"{key}/{m_key}"].ravel().astype(np.float64)
            assert np.all(np.isfinite(arr)), (key, m_key)
            scores[col] = arr

        pos = g["pos_row_idx"].to_numpy(dtype=np.int64)
        neg = g["neg_row_idx"].to_numpy(dtype=np.int64)
        csv_lp = g["loc_pos"].to_numpy(dtype=np.int64)
        csv_ln = g["loc_neg"].to_numpy(dtype=np.int64)

        # Strict per-release integrity checks: labels, LOC, caliper, direction, non-reuse
        assert np.all(y[pos] == 1) and np.all(y[neg] == 0), key
        lp = loc_i[pos]
        ln = loc_i[neg]
        assert np.array_equal(lp, csv_lp) and np.array_equal(ln, csv_ln), key
        assert np.all(lp > 0) and np.all(ln > 0), key
        assert np.all(10 * np.maximum(lp, ln) <= 11 * np.minimum(lp, ln)), key
        assert len(np.unique(pos)) == len(pos) and len(np.unique(neg)) == len(neg), key
        assert set(pos.tolist()).isdisjoint(set(neg.tolist())), key

        n_all = int(len(pos))
        ex = lp == ln
        ne = lp != ln
        gt = lp > ln
        lt = lp < ln
        n_ex = int(ex.sum())
        n_ne = int(ne.sum())
        n_gt = int(gt.sum())
        n_lt = int(lt.sum())
        assert n_gt == n_lt, (key, n_gt, n_lt)
        assert n_ex + n_ne == n_all and n_gt + n_lt == n_ne

        # Compute wins and ties
        sz_d = scores["size"][pos] - scores["size"][neg]
        tr_d = scores["target_rank"][pos] - scores["target_rank"][neg]
        lr_d = scores["lr"][pos] - scores["lr"][neg]

        sz_w = 0.5 + 0.5 * np.sign(sz_d)
        tr_w = 0.5 + 0.5 * np.sign(tr_d)
        lr_w = 0.5 + 0.5 * np.sign(lr_d)

        # Cross-check overall assigned C against decomposition.csv (< 1e-12)
        assert abs(float(sz_w.mean()) - decomp_map[(key, "ManualDown_Size")]) < 1e-12
        assert abs(float(tr_w.mean()) - decomp_map[(key, "TargetOnly_MeanRank")]) < 1e-12
        assert abs(float(lr_w.mean()) - decomp_map[(key, "HDP_Random_LR")]) < 1e-12
        assert abs(float(sz_w.mean()) - 0.5) < 1e-15

        sz_t = sz_d == 0.0
        tr_t = tr_d == 0.0
        lr_t = lr_d == 0.0
        both_t = tr_t & lr_t
        tr_only_t = tr_t & (~lr_t)
        lr_only_t = (~tr_t) & lr_t

        has_ex = int(n_ex > 0)
        has_ne = int(n_ne > 0)
        in_common = int(has_ex == 1 and has_ne == 1)
        if in_common == 1:
            excl_reason = "none"
        elif has_ex == 0:
            excl_reason = "no_exact_pairs"
        else:
            excl_reason = "no_nonexact_pairs"

        row: dict[str, object] = {
            "target": key,
            "parent": parent,
            "is_prop": int(parent == PROP_PARENT),
            "n_pairs": n_all,
            "n_exact": n_ex,
            "n_nonexact": n_ne,
            "n_pos_longer": n_gt,
            "n_pos_shorter": n_lt,
            "has_exact": has_ex,
            "has_nonexact": has_ne,
            "in_common_support": in_common,
            "exclusion_reason": excl_reason,
            "exact_mean_loc": float(lp[ex].mean()) if n_ex > 0 else np.nan,
            "exact_median_loc": float(np.median(lp[ex])) if n_ex > 0 else np.nan,
            "nonexact_mean_pos_loc": float(lp[ne].mean()) if n_ne > 0 else np.nan,
            "nonexact_median_pos_loc": float(np.median(lp[ne])) if n_ne > 0 else np.nan,
            "nonexact_mean_abs_loc_diff": float(np.abs(lp[ne] - ln[ne]).mean()) if n_ne > 0 else np.nan,
            "all_size": float(sz_w.mean()),
            "all_target_rank": float(tr_w.mean()),
            "all_lr": float(lr_w.mean()),
            "all_lr_minus_tr": float(lr_w.mean() - tr_w.mean()),
            "all_size_ties": int(sz_t.sum()),
            "all_tr_ties": int(tr_t.sum()),
            "all_lr_ties": int(lr_t.sum()),
            "all_both_lr_tr_ties": int(both_t.sum()),
            "exact_size_win_sum": float(sz_w[ex].sum()) if n_ex > 0 else 0.0,
            "exact_tr_win_sum": float(tr_w[ex].sum()) if n_ex > 0 else 0.0,
            "exact_lr_win_sum": float(lr_w[ex].sum()) if n_ex > 0 else 0.0,
            "exact_size": float(sz_w[ex].mean()) if n_ex > 0 else np.nan,
            "exact_target_rank": float(tr_w[ex].mean()) if n_ex > 0 else np.nan,
            "exact_lr": float(lr_w[ex].mean()) if n_ex > 0 else np.nan,
            "exact_lr_minus_tr": float(lr_w[ex].mean() - tr_w[ex].mean()) if n_ex > 0 else np.nan,
            "exact_size_ties": int((sz_t & ex).sum()),
            "exact_tr_ties": int((tr_t & ex).sum()),
            "exact_lr_ties": int((lr_t & ex).sum()),
            "exact_both_lr_tr_ties": int((both_t & ex).sum()),
            "exact_tr_only_ties": int((tr_only_t & ex).sum()),
            "exact_lr_only_ties": int((lr_only_t & ex).sum()),
            "nonexact_size_win_sum": float(sz_w[ne].sum()) if n_ne > 0 else 0.0,
            "nonexact_tr_win_sum": float(tr_w[ne].sum()) if n_ne > 0 else 0.0,
            "nonexact_lr_win_sum": float(lr_w[ne].sum()) if n_ne > 0 else 0.0,
            "nonexact_size": float(sz_w[ne].mean()) if n_ne > 0 else np.nan,
            "nonexact_target_rank": float(tr_w[ne].mean()) if n_ne > 0 else np.nan,
            "nonexact_lr": float(lr_w[ne].mean()) if n_ne > 0 else np.nan,
            "nonexact_lr_minus_tr": float(lr_w[ne].mean() - tr_w[ne].mean()) if n_ne > 0 else np.nan,
            "nonexact_size_ties": int((sz_t & ne).sum()),
            "nonexact_tr_ties": int((tr_t & ne).sum()),
            "nonexact_lr_ties": int((lr_t & ne).sum()),
            "nonexact_both_lr_tr_ties": int((both_t & ne).sum()),
            "nonexact_tr_only_ties": int((tr_only_t & ne).sum()),
            "nonexact_lr_only_ties": int((lr_only_t & ne).sum()),
            "nonexact_gt_tr": float(tr_w[gt].mean()) if n_gt > 0 else np.nan,
            "nonexact_lt_tr": float(tr_w[lt].mean()) if n_lt > 0 else np.nan,
            "nonexact_gt_lr": float(lr_w[gt].mean()) if n_gt > 0 else np.nan,
            "nonexact_lt_lr": float(lr_w[lt].mean()) if n_lt > 0 else np.nan,
        }

        if n_ex > 0:
            assert abs(float(row["exact_size"]) - 0.5) < 1e-15
        if n_ne > 0:
            assert abs(float(row["nonexact_size"]) - 0.5) < 1e-15

        pure_python_verify_release(loc_i, y, scores, pos, neg, row)
        rel_rows.append(row)

    rel_df = pd.DataFrame(rel_rows)
    assert len(rel_df) == 75
    assert int(rel_df["n_pairs"].sum()) == 15428
    assert int(rel_df["n_exact"].sum()) == 12162
    assert int(rel_df["n_nonexact"].sum()) == 3266
    assert int(rel_df["n_pos_longer"].sum()) == 1633
    assert int(rel_df["n_pos_shorter"].sum()) == 1633
    assert int(rel_df["exact_tr_only_ties"].sum()) == 0
    assert int(rel_df["exact_lr_only_ties"].sum()) == 0
    assert int(rel_df["nonexact_tr_only_ties"].sum()) == 0
    assert int(rel_df["nonexact_lr_only_ties"].sum()) == 0
    assert int(rel_df["all_both_lr_tr_ties"].sum()) == 539
    assert int(rel_df["exact_both_lr_tr_ties"].sum()) == 539
    assert int(rel_df["nonexact_both_lr_tr_ties"].sum()) == 0

    excl_df = rel_df[rel_df["in_common_support"] == 0].sort_values("target")
    assert excl_df["target"].tolist() == ["SOFTLAB/ar3", "SOFTLAB/ar5"]
    assert excl_df["exclusion_reason"].tolist() == ["no_nonexact_pairs", "no_exact_pairs"]

    rel_df.to_csv(base / "stratum36_releases.csv", index=False)

    # Assemble summary rows
    summary_rows: list[dict[str, object]] = []

    def add_pair_block(scope_tag: str, scope_label: str, df_sub: pd.DataFrame) -> None:
        sup_ex = df_sub[df_sub["n_exact"] > 0]
        sup_ne = df_sub[df_sub["n_nonexact"] > 0]

        n_ex = int(sup_ex["n_exact"].sum())
        sz_ex = float(sup_ex["exact_size_win_sum"].sum() / n_ex)
        tr_ex = float(sup_ex["exact_tr_win_sum"].sum() / n_ex)
        lr_ex = float(sup_ex["exact_lr_win_sum"].sum() / n_ex)
        gap_ex = lr_ex - tr_ex

        n_ne = int(sup_ne["n_nonexact"].sum())
        sz_ne = float(sup_ne["nonexact_size_win_sum"].sum() / n_ne)
        tr_ne = float(sup_ne["nonexact_tr_win_sum"].sum() / n_ne)
        lr_ne = float(sup_ne["nonexact_lr_win_sum"].sum() / n_ne)
        gap_ne = lr_ne - tr_ne

        summary_rows.append(
            {
                "key": f"pair_{scope_tag}_exact",
                "aggregation": "pair_weighted",
                "scope": scope_tag,
                "stratum": "exact_loc",
                "label": f"Exact LOC (pair-wt., {scope_label})",
                "supported_releases": int(len(sup_ex)),
                "supported_parents": int(sup_ex["parent"].nunique()),
                "pairs": n_ex,
                "size_ties": int(sup_ex["exact_size_ties"].sum()),
                "tr_ties": int(sup_ex["exact_tr_ties"].sum()),
                "lr_ties": int(sup_ex["exact_lr_ties"].sum()),
                "both_lr_tr_ties": int(sup_ex["exact_both_lr_tr_ties"].sum()),
                "size": sz_ex,
                "size_ci_lo": np.nan,
                "size_ci_hi": np.nan,
                "target_rank": tr_ex,
                "target_rank_ci_lo": np.nan,
                "target_rank_ci_hi": np.nan,
                "lr": lr_ex,
                "lr_ci_lo": np.nan,
                "lr_ci_hi": np.nan,
                "lr_minus_tr": gap_ex,
                "lr_minus_tr_ci_lo": np.nan,
                "lr_minus_tr_ci_hi": np.nan,
            }
        )
        summary_rows.append(
            {
                "key": f"pair_{scope_tag}_nonexact",
                "aggregation": "pair_weighted",
                "scope": scope_tag,
                "stratum": "nonexact_loc",
                "label": f"Non-exact LOC (pair-wt., {scope_label})",
                "supported_releases": int(len(sup_ne)),
                "supported_parents": int(sup_ne["parent"].nunique()),
                "pairs": n_ne,
                "size_ties": int(sup_ne["nonexact_size_ties"].sum()),
                "tr_ties": int(sup_ne["nonexact_tr_ties"].sum()),
                "lr_ties": int(sup_ne["nonexact_lr_ties"].sum()),
                "both_lr_tr_ties": int(sup_ne["nonexact_both_lr_tr_ties"].sum()),
                "size": sz_ne,
                "size_ci_lo": np.nan,
                "size_ci_hi": np.nan,
                "target_rank": tr_ne,
                "target_rank_ci_lo": np.nan,
                "target_rank_ci_hi": np.nan,
                "lr": lr_ne,
                "lr_ci_lo": np.nan,
                "lr_ci_hi": np.nan,
                "lr_minus_tr": gap_ne,
                "lr_minus_tr_ci_lo": np.nan,
                "lr_minus_tr_ci_hi": np.nan,
            }
        )
        summary_rows.append(
            {
                "key": f"pair_{scope_tag}_ne_minus_ex",
                "aggregation": "pair_weighted",
                "scope": scope_tag,
                "stratum": "nonexact_minus_exact",
                "label": f"Non-exact minus exact (pair-wt., {scope_label})",
                "supported_releases": int(len(df_sub)),
                "supported_parents": int(df_sub["parent"].nunique()),
                "pairs": n_ex + n_ne,
                "size_ties": np.nan,
                "tr_ties": np.nan,
                "lr_ties": np.nan,
                "both_lr_tr_ties": np.nan,
                "size": sz_ne - sz_ex,
                "size_ci_lo": np.nan,
                "size_ci_hi": np.nan,
                "target_rank": tr_ne - tr_ex,
                "target_rank_ci_lo": np.nan,
                "target_rank_ci_hi": np.nan,
                "lr": lr_ne - lr_ex,
                "lr_ci_lo": np.nan,
                "lr_ci_hi": np.nan,
                "lr_minus_tr": gap_ne - gap_ex,
                "lr_minus_tr_ci_lo": np.nan,
                "lr_minus_tr_ci_hi": np.nan,
            }
        )

    def add_common_parent_block(scope_tag: str, scope_label: str, df_sub: pd.DataFrame) -> None:
        common = df_sub[df_sub["in_common_support"] == 1].copy()
        par = common.groupby("parent", sort=True)[
            [
                "exact_size",
                "exact_target_rank",
                "exact_lr",
                "nonexact_size",
                "nonexact_target_rank",
                "nonexact_lr",
            ]
        ].mean()
        n_rel = int(len(common))
        n_par = int(len(par))
        n_ex = int(common["n_exact"].sum())
        n_ne = int(common["n_nonexact"].sum())

        ex_sz = par["exact_size"].to_numpy(dtype=np.float64)
        ex_tr = par["exact_target_rank"].to_numpy(dtype=np.float64)
        ex_lr = par["exact_lr"].to_numpy(dtype=np.float64)
        ex_gap = ex_lr - ex_tr

        ne_sz = par["nonexact_size"].to_numpy(dtype=np.float64)
        ne_tr = par["nonexact_target_rank"].to_numpy(dtype=np.float64)
        ne_lr = par["nonexact_lr"].to_numpy(dtype=np.float64)
        ne_gap = ne_lr - ne_tr

        d_sz = ne_sz - ex_sz
        d_tr = ne_tr - ex_tr
        d_lr = ne_lr - ex_lr
        d_gap = ne_gap - ex_gap

        prefix = "common_parent" if scope_tag == "all" else f"common_parent_{scope_tag}"
        for st_key, st_name, lbl, pairs_n, ties_sz, ties_tr, ties_lr, ties_both, v_sz, v_tr, v_lr, v_gap in [
            (
                f"{prefix}_exact",
                "exact_loc",
                f"Exact LOC (common, {scope_label})",
                n_ex,
                int(common["exact_size_ties"].sum()),
                int(common["exact_tr_ties"].sum()),
                int(common["exact_lr_ties"].sum()),
                int(common["exact_both_lr_tr_ties"].sum()),
                ex_sz,
                ex_tr,
                ex_lr,
                ex_gap,
            ),
            (
                f"{prefix}_nonexact",
                "nonexact_loc",
                f"Non-exact LOC (common, {scope_label})",
                n_ne,
                int(common["nonexact_size_ties"].sum()),
                int(common["nonexact_tr_ties"].sum()),
                int(common["nonexact_lr_ties"].sum()),
                int(common["nonexact_both_lr_tr_ties"].sum()),
                ne_sz,
                ne_tr,
                ne_lr,
                ne_gap,
            ),
            (
                f"{prefix}_ne_minus_ex",
                "nonexact_minus_exact",
                f"Non-exact minus exact (common, {scope_label})",
                n_ex + n_ne,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                d_sz,
                d_tr,
                d_lr,
                d_gap,
            ),
        ]:
            sz_lo, sz_hi = boot_ci(v_sz)
            tr_lo, tr_hi = boot_ci(v_tr)
            lr_lo, lr_hi = boot_ci(v_lr)
            g_lo, g_hi = boot_ci(v_gap)
            summary_rows.append(
                {
                    "key": st_key,
                    "aggregation": "common_release_then_parent_equal",
                    "scope": scope_tag,
                    "stratum": st_name,
                    "label": lbl,
                    "supported_releases": n_rel,
                    "supported_parents": n_par,
                    "pairs": pairs_n,
                    "size_ties": ties_sz,
                    "tr_ties": ties_tr,
                    "lr_ties": ties_lr,
                    "both_lr_tr_ties": ties_both,
                    "size": float(v_sz.mean()),
                    "size_ci_lo": sz_lo,
                    "size_ci_hi": sz_hi,
                    "target_rank": float(v_tr.mean()),
                    "target_rank_ci_lo": tr_lo,
                    "target_rank_ci_hi": tr_hi,
                    "lr": float(v_lr.mean()),
                    "lr_ci_lo": lr_lo,
                    "lr_ci_hi": lr_hi,
                    "lr_minus_tr": float(v_gap.mean()),
                    "lr_minus_tr_ci_lo": g_lo,
                    "lr_minus_tr_ci_hi": g_hi,
                }
            )

    add_pair_block("all", "all", rel_df)
    add_pair_block("noprop", "no prop", rel_df[rel_df["is_prop"] == 0])
    add_common_parent_block("all", "37 par.", rel_df)
    add_common_parent_block("noprop", "no prop", rel_df[rel_df["is_prop"] == 0])

    sum_df = pd.DataFrame(summary_rows)
    for icol in ("size_ties", "tr_ties", "lr_ties", "both_lr_tr_ties"):
        sum_df[icol] = pd.array(sum_df[icol], dtype="Int64")
    assert len(sum_df) == 12
    sum_df.to_csv(base / "stratum36_summary.csv", index=False)

    build_tex_table(sum_df, base.parent / "generated/stratum36.tex")

    print("Verified all 75 releases (labels, LOC, caliper, directional balance, non-reuse, <1e-12 vs decomposition.csv, pure-Python loop).")
    print(f"Common support: 73/75 releases, 37/39 parents, 15,425 pairs (12,161 exact, 3,264 non-exact); excluded: {', '.join(excl_df['target'].tolist())}.")
    print(
        f"Simultaneous LR & Rank ties: {int(rel_df['all_both_lr_tr_ties'].sum())}/15,428 "
        f"(exact: {int(rel_df['exact_both_lr_tr_ties'].sum())}/12,162; non-exact: {int(rel_df['nonexact_both_lr_tr_ties'].sum())}/3,266; "
        f"prop: {int(rel_df.loc[rel_df['is_prop']==1, 'exact_both_lr_tr_ties'].sum())}, "
        f"non-prop: {int(rel_df.loc[rel_df['is_prop']==0, 'exact_both_lr_tr_ties'].sum())}; "
        f"{int((rel_df['all_both_lr_tr_ties']>0).sum())}/75 releases, "
        f"{int(rel_df.loc[rel_df['all_both_lr_tr_ties']>0, 'parent'].nunique())}/39 parents)."
    )
    print("\nSummary:")
    view_cols = [
        "key",
        "supported_releases",
        "supported_parents",
        "pairs",
        "both_lr_tr_ties",
        "size",
        "target_rank",
        "lr",
        "lr_minus_tr",
        "lr_minus_tr_ci_lo",
        "lr_minus_tr_ci_hi",
    ]
    print(sum_df[view_cols].to_string(index=False))


if __name__ == "__main__":
    main()
