"""Pre-specified matching-protocol sensitivity analysis (v24).

Standalone, deterministic script. Run from source/evidence/:
    python -X utf8 -B weighting24.py

Inputs (read-only):
  - modules.npz
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json
  - decomposition.csv (for exact cross-check of assigned matching C)

Outputs:
  - weighting24_releases.csv
  - weighting24_summary.csv
  - ../generated/protocol_weights.tex
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd


MODELS = [
    ("ManualDown_Size", "size", "Size"),
    ("TargetOnly_MeanRank", "target_rank", "Target rank"),
    ("HDP_Random_LR", "lr", "Random LR"),
]

SCHEMES = [
    ("all_edges", "All eligible edges"),
    ("pos_equal", "Eligible positives equal"),
    ("exact_edges", "Exact-length edges"),
    ("assigned_C", "Assigned matching (C)"),
]


def boot_ci(values: np.ndarray, seed: int = 42, reps: int = 50000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def compute_release_fast(
    loc_i: np.ndarray,
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    pos_assigned: np.ndarray,
    neg_assigned: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Fast exact computation for all four schemes on one release."""
    pos = np.where((y == 1) & (loc_i > 0))[0]
    neg = np.where((y == 0) & (loc_i > 0))[0]
    order_n = np.argsort(loc_i[neg], kind="mergesort")
    neg = neg[order_n]
    q = loc_i[neg]

    # Precompute interval bounds per positive
    lp_all = loc_i[pos]
    l_all = np.searchsorted(q * 11, lp_all * 10, side="left")
    h_all = np.searchsorted(q * 10, lp_all * 11, side="right")
    el_all = np.searchsorted(q, lp_all, side="left")
    eh_all = np.searchsorted(q, lp_all, side="right")

    # Coverage counts via difference arrays (same logic as review22.py)
    elig_mask = l_all < h_all
    pos_cov_elig = int(elig_mask.sum())
    neg_cov_elig = int(
        (
            np.cumsum(
                np.bincount(l_all[elig_mask], minlength=len(q) + 1)
                - np.bincount(h_all[elig_mask], minlength=len(q) + 1)
            )[:-1]
            > 0
        ).sum()
    )

    exact_mask = el_all < eh_all
    pos_cov_exact = int(exact_mask.sum())
    neg_cov_exact = int(
        (
            np.cumsum(
                np.bincount(el_all[exact_mask], minlength=len(q) + 1)
                - np.bincount(eh_all[exact_mask], minlength=len(q) + 1)
            )[:-1]
            > 0
        ).sum()
    )

    edges_all = int((h_all - l_all).sum())
    edges_exact = int((eh_all - el_all).sum())

    # Group positives by unique LOC for O((k_p + k_n) log k_n) exact win counts
    order_p = np.argsort(lp_all, kind="mergesort")
    pos_sorted = pos[order_p]
    lp_sorted = lp_all[order_p]
    l_sorted = l_all[order_p]
    h_sorted = h_all[order_p]
    el_sorted = el_all[order_p]
    eh_sorted = eh_all[order_p]

    uniq_lp, start_idx, counts = np.unique(lp_sorted, return_index=True, return_counts=True)

    # Accumulators
    num_all = {col: 0.0 for _, col, _ in MODELS}
    num_pos = {col: 0.0 for _, col, _ in MODELS}
    num_exact = {col: 0.0 for _, col, _ in MODELS}

    dir_all = np.zeros(3, dtype=np.float64)  # [pos>neg, eq, pos<neg]
    dir_pos = np.zeros(3, dtype=np.float64)

    for s_i, cnt in zip(start_idx, counts):
        l = int(l_sorted[s_i])
        h = int(h_sorted[s_i])
        if l >= h:
            continue
        el = int(el_sorted[s_i])
        eh = int(eh_sorted[s_i])
        deg = h - l
        p_idx = pos_sorted[s_i : s_i + cnt]

        n_gt = el - l
        n_eq = eh - el
        n_lt = h - eh
        assert n_gt + n_eq + n_lt == deg

        dir_all[0] += cnt * n_gt
        dir_all[1] += cnt * n_eq
        dir_all[2] += cnt * n_lt

        dir_pos[0] += cnt * (n_gt / deg)
        dir_pos[1] += cnt * (n_eq / deg)
        dir_pos[2] += cnt * (n_lt / deg)

        n_idx = neg[l:h]
        n_eq_idx = neg[el:eh]

        for _, col, _ in MODELS:
            sc = scores[col]
            ps = sc[p_idx]

            ns = np.sort(sc[n_idx])
            less = np.searchsorted(ns, ps, side="left")
            le = np.searchsorted(ns, ps, side="right")
            wins = (less + 0.5 * (le - less)).sum()
            num_all[col] += float(wins)
            num_pos[col] += float(wins) / deg

            if el < eh:
                ns_eq = np.sort(sc[n_eq_idx])
                less_e = np.searchsorted(ns_eq, ps, side="left")
                le_e = np.searchsorted(ns_eq, ps, side="right")
                wins_e = (less_e + 0.5 * (le_e - less_e)).sum()
                num_exact[col] += float(wins_e)

    # Scheme 1: all_edges
    if edges_all > 0:
        res_all = {
            "edges": edges_all,
            "pos_cov": pos_cov_elig,
            "neg_cov": neg_cov_elig,
            "dir_pos_longer": float(dir_all[0] / edges_all),
            "dir_equal": float(dir_all[1] / edges_all),
            "dir_pos_shorter": float(dir_all[2] / edges_all),
            **{col: float(num_all[col] / edges_all) for _, col, _ in MODELS},
        }
    else:
        res_all = {
            "edges": 0,
            "pos_cov": 0,
            "neg_cov": 0,
            "dir_pos_longer": np.nan,
            "dir_equal": np.nan,
            "dir_pos_shorter": np.nan,
            **{col: np.nan for _, col, _ in MODELS},
        }

    # Scheme 2: pos_equal
    if pos_cov_elig > 0:
        res_pos = {
            "edges": edges_all,
            "pos_cov": pos_cov_elig,
            "neg_cov": neg_cov_elig,
            "dir_pos_longer": float(dir_pos[0] / pos_cov_elig),
            "dir_equal": float(dir_pos[1] / pos_cov_elig),
            "dir_pos_shorter": float(dir_pos[2] / pos_cov_elig),
            **{col: float(num_pos[col] / pos_cov_elig) for _, col, _ in MODELS},
        }
    else:
        res_pos = {
            "edges": 0,
            "pos_cov": 0,
            "neg_cov": 0,
            "dir_pos_longer": np.nan,
            "dir_equal": np.nan,
            "dir_pos_shorter": np.nan,
            **{col: np.nan for _, col, _ in MODELS},
        }

    # Scheme 3: exact_edges
    if edges_exact > 0:
        res_exact = {
            "edges": edges_exact,
            "pos_cov": pos_cov_exact,
            "neg_cov": neg_cov_exact,
            "dir_pos_longer": 0.0,
            "dir_equal": 1.0,
            "dir_pos_shorter": 0.0,
            **{col: float(num_exact[col] / edges_exact) for _, col, _ in MODELS},
        }
    else:
        res_exact = {
            "edges": 0,
            "pos_cov": 0,
            "neg_cov": 0,
            "dir_pos_longer": np.nan,
            "dir_equal": np.nan,
            "dir_pos_shorter": np.nan,
            **{col: np.nan for _, col, _ in MODELS},
        }

    # Scheme 4: assigned_C
    n_c = len(pos_assigned)
    if n_c > 0:
        lp_c = loc_i[pos_assigned]
        ln_c = loc_i[neg_assigned]
        assert np.all(lp_c > 0) and np.all(ln_c > 0)
        assert np.all(10 * np.maximum(lp_c, ln_c) <= 11 * np.minimum(lp_c, ln_c))
        res_c = {
            "edges": int(n_c),
            "pos_cov": int(len(np.unique(pos_assigned))),
            "neg_cov": int(len(np.unique(neg_assigned))),
            "dir_pos_longer": float((lp_c > ln_c).mean()),
            "dir_equal": float((lp_c == ln_c).mean()),
            "dir_pos_shorter": float((lp_c < ln_c).mean()),
        }
        for _, col, _ in MODELS:
            sc = scores[col]
            wins_c = 0.5 + 0.5 * np.sign(sc[pos_assigned] - sc[neg_assigned])
            res_c[col] = float(wins_c.mean())
    else:
        res_c = {
            "edges": 0,
            "pos_cov": 0,
            "neg_cov": 0,
            "dir_pos_longer": np.nan,
            "dir_equal": np.nan,
            "dir_pos_shorter": np.nan,
            **{col: np.nan for _, col, _ in MODELS},
        }

    return {
        "all_edges": res_all,
        "pos_equal": res_pos,
        "exact_edges": res_exact,
        "assigned_C": res_c,
    }


def compute_release_bruteforce(
    loc_i: np.ndarray,
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    pos_assigned: np.ndarray,
    neg_assigned: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Independent O(|P| * |N|) nested-loop verification implementation."""
    pos = [int(i) for i in range(len(y)) if y[i] == 1 and loc_i[i] > 0]
    neg = [int(i) for i in range(len(y)) if y[i] == 0 and loc_i[i] > 0]

    def win(a: float, b: float) -> float:
        if a > b:
            return 1.0
        if a < b:
            return 0.0
        return 0.5

    edges_all = 0
    pos_set_all = set()
    neg_set_all = set()
    dir_all = [0.0, 0.0, 0.0]
    num_all = {col: 0.0 for _, col, _ in MODELS}

    dir_pos = [0.0, 0.0, 0.0]
    num_pos = {col: 0.0 for _, col, _ in MODELS}

    edges_exact = 0
    pos_set_exact = set()
    neg_set_exact = set()
    num_exact = {col: 0.0 for _, col, _ in MODELS}

    for p in pos:
        lp = int(loc_i[p])
        partners = []
        for n in neg:
            ln = int(loc_i[n])
            hi = lp if lp >= ln else ln
            lo = ln if lp >= ln else lp
            if 10 * hi <= 11 * lo:
                partners.append(n)
        if not partners:
            continue
        pos_set_all.add(p)
        deg = len(partners)
        edges_all += deg
        p_dir = [0.0, 0.0, 0.0]
        p_wins = {col: 0.0 for _, col, _ in MODELS}
        for n in partners:
            neg_set_all.add(n)
            ln = int(loc_i[n])
            if lp > ln:
                dir_all[0] += 1.0
                p_dir[0] += 1.0
            elif lp == ln:
                dir_all[1] += 1.0
                p_dir[1] += 1.0
                edges_exact += 1
                pos_set_exact.add(p)
                neg_set_exact.add(n)
            else:
                dir_all[2] += 1.0
                p_dir[2] += 1.0
            for _, col, _ in MODELS:
                w = win(float(scores[col][p]), float(scores[col][n]))
                num_all[col] += w
                p_wins[col] += w
                if lp == ln:
                    num_exact[col] += w
        for k in range(3):
            dir_pos[k] += p_dir[k] / deg
        for _, col, _ in MODELS:
            num_pos[col] += p_wins[col] / deg

    out = {}
    if edges_all > 0:
        out["all_edges"] = {
            "edges": edges_all,
            "pos_cov": len(pos_set_all),
            "neg_cov": len(neg_set_all),
            "dir_pos_longer": dir_all[0] / edges_all,
            "dir_equal": dir_all[1] / edges_all,
            "dir_pos_shorter": dir_all[2] / edges_all,
            **{col: num_all[col] / edges_all for _, col, _ in MODELS},
        }
        np_cov = len(pos_set_all)
        out["pos_equal"] = {
            "edges": edges_all,
            "pos_cov": np_cov,
            "neg_cov": len(neg_set_all),
            "dir_pos_longer": dir_pos[0] / np_cov,
            "dir_equal": dir_pos[1] / np_cov,
            "dir_pos_shorter": dir_pos[2] / np_cov,
            **{col: num_pos[col] / np_cov for _, col, _ in MODELS},
        }
    else:
        for sc_name in ("all_edges", "pos_equal"):
            out[sc_name] = {
                "edges": 0,
                "pos_cov": 0,
                "neg_cov": 0,
                "dir_pos_longer": np.nan,
                "dir_equal": np.nan,
                "dir_pos_shorter": np.nan,
                **{col: np.nan for _, col, _ in MODELS},
            }

    if edges_exact > 0:
        out["exact_edges"] = {
            "edges": edges_exact,
            "pos_cov": len(pos_set_exact),
            "neg_cov": len(neg_set_exact),
            "dir_pos_longer": 0.0,
            "dir_equal": 1.0,
            "dir_pos_shorter": 0.0,
            **{col: num_exact[col] / edges_exact for _, col, _ in MODELS},
        }
    else:
        out["exact_edges"] = {
            "edges": 0,
            "pos_cov": 0,
            "neg_cov": 0,
            "dir_pos_longer": np.nan,
            "dir_equal": np.nan,
            "dir_pos_shorter": np.nan,
            **{col: np.nan for _, col, _ in MODELS},
        }

    n_c = len(pos_assigned)
    if n_c > 0:
        d_c = [0.0, 0.0, 0.0]
        w_c = {col: 0.0 for _, col, _ in MODELS}
        for p, n in zip(pos_assigned, neg_assigned):
            lp, ln = int(loc_i[p]), int(loc_i[n])
            if lp > ln:
                d_c[0] += 1.0
            elif lp == ln:
                d_c[1] += 1.0
            else:
                d_c[2] += 1.0
            for _, col, _ in MODELS:
                w_c[col] += win(float(scores[col][p]), float(scores[col][n]))
        out["assigned_C"] = {
            "edges": n_c,
            "pos_cov": len(set(int(x) for x in pos_assigned)),
            "neg_cov": len(set(int(x) for x in neg_assigned)),
            "dir_pos_longer": d_c[0] / n_c,
            "dir_equal": d_c[1] / n_c,
            "dir_pos_shorter": d_c[2] / n_c,
            **{col: w_c[col] / n_c for _, col, _ in MODELS},
        }
    return out


def format_tex_table(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Write a compact, clear publication-ready LaTeX table."""
    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Matching-protocol sensitivity across four fixed-score within-release weightings.}",
        r"\label{t:protocol_weights}\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule",
        r"Protocol & Edges & Pos / Neg & Rel / Par & $> / = / <$ (\%) & Size & Rank & Random LR & $\Delta$ (pp) & 95\% CI (pp)\\\midrule",
    ]
    for row in summary_df.itertuples(index=False):
        pos_neg = f"{int(row.pos_cov):,} / {int(row.neg_cov):,}"
        rel_par = f"{int(row.supported_releases)} / {int(row.supported_parents)}"
        dirs = (
            f"{100 * row.dir_pos_longer:.1f} / "
            f"{100 * row.dir_equal:.1f} / "
            f"{100 * row.dir_pos_shorter:.1f}"
        )
        delta_pp = f"{100 * row.diff_lr_minus_tr:+.3f}"
        ci_pp = f"[{100 * row.diff_ci_lo:+.2f}, {100 * row.diff_ci_hi:+.2f}]"
        lines.append(
            f"{row.label} & {int(row.edges):,} & {pos_neg} & {rel_par} & {dirs} & "
            f"{row.size:.4f} & {row.target_rank:.4f} & {row.lr:.4f} & {delta_pp} & {ci_pp}\\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"All four protocols reuse the same fixed cached target-level module scores under the exact integer caliper $10\max \le 11\min$ with positive LOC and ties scored $0.5$. "
        r"Pos / Neg counts unique positive and negative modules covered across releases; Rel / Par counts supported releases (of 75) and parents (of 39) without zero-filling unsupported units. "
        r"Direction shares ($>$ positive longer, $=$ equal length, $<$ positive shorter) and concordances average within each supported release, then equally across supported releases per parent, then equally across supported parents. "
        r"$\Delta$ is Random LR minus target mean rank (Rank) in percentage points, with paired parent bootstrap 95\% intervals (50,000 replicates, seed 42) over supported parents.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    base = Path(__file__).resolve().parent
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

    release_rows = []
    brute_checked = []

    for (fam, pr), g in t.groupby(["family", "project"], sort=True):
        key = f"{fam}/{pr}"
        parent = pm[key]
        loc_raw = M[f"{key}/ManualDown_Size"].ravel()
        assert np.all(np.isfinite(loc_raw)) and np.all(loc_raw == np.floor(loc_raw)), key
        loc_i = loc_raw.astype(np.int64)
        y = M[f"{key}/y"].ravel()
        scores = {}
        for m_key, col, _ in MODELS:
            arr = M[f"{key}/{m_key}"].ravel().astype(np.float64)
            assert np.all(np.isfinite(arr)), (key, m_key)
            scores[col] = arr

        pos_assigned = g["pos_row_idx"].to_numpy(dtype=np.int64)
        neg_assigned = g["neg_row_idx"].to_numpy(dtype=np.int64)
        assert np.all(y[pos_assigned] == 1) and np.all(y[neg_assigned] == 0)

        res = compute_release_fast(loc_i, y, scores, pos_assigned, neg_assigned)

        # Cross-check assigned_C against decomposition.csv to < 1e-12
        for m_key, col, _ in MODELS:
            ref_c = decomp_map[(key, m_key)]
            got_c = res["assigned_C"][col]
            assert abs(got_c - ref_c) < 1e-12, (key, m_key, got_c, ref_c)

        # Independent brute-force verification on all small targets (|P| * |N| <= 50,000)
        n_pos_tot = int(((y == 1) & (loc_i > 0)).sum())
        n_neg_tot = int(((y == 0) & (loc_i > 0)).sum())
        if n_pos_tot * n_neg_tot <= 50000:
            bf = compute_release_bruteforce(loc_i, y, scores, pos_assigned, neg_assigned)
            for sc_key, _ in SCHEMES:
                for field in (
                    "edges",
                    "pos_cov",
                    "neg_cov",
                    "dir_pos_longer",
                    "dir_equal",
                    "dir_pos_shorter",
                    "size",
                    "target_rank",
                    "lr",
                ):
                    v1 = res[sc_key][field]
                    v2 = bf[sc_key][field]
                    if np.isnan(v1) and np.isnan(v2):
                        continue
                    assert abs(v1 - v2) < 1e-12, (key, sc_key, field, v1, v2)
            brute_checked.append(key)

        for sc_key, _ in SCHEMES:
            r = res[sc_key]
            release_rows.append(
                {
                    "scheme": sc_key,
                    "target": key,
                    "parent": parent,
                    "n_pos_positive_loc": n_pos_tot,
                    "n_neg_positive_loc": n_neg_tot,
                    "edges": r["edges"],
                    "pos_cov": r["pos_cov"],
                    "neg_cov": r["neg_cov"],
                    "supported": int(r["edges"] > 0),
                    "dir_pos_longer": r["dir_pos_longer"],
                    "dir_equal": r["dir_equal"],
                    "dir_pos_shorter": r["dir_pos_shorter"],
                    "size": r["size"],
                    "target_rank": r["target_rank"],
                    "lr": r["lr"],
                }
            )

    rel_df = pd.DataFrame(release_rows)
    rel_df.to_csv(base / "weighting24_releases.csv", index=False)

    # Verify total eligible edges == 5,981,695 and brute-force check ran on multiple small targets
    all_edges_total = int(rel_df.loc[rel_df["scheme"] == "all_edges", "edges"].sum())
    assert all_edges_total == 5981695, all_edges_total
    assert len(brute_checked) >= 10, len(brute_checked)

    # Post-hoc common-support check: releases supported under all four schemes (74 releases, 38 parents)
    common_mask = rel_df.groupby("target")["supported"].min()
    common_targets = set(common_mask[common_mask == 1].index)
    excluded_targets = sorted(set(common_mask[common_mask == 0].index))
    assert excluded_targets == ["SOFTLAB/ar5"], excluded_targets
    assert len(common_targets) == 74, len(common_targets)
    common_parents = rel_df.loc[
        (rel_df["scheme"] == "all_edges") & (rel_df["target"].isin(common_targets)),
        "parent",
    ].nunique()
    assert common_parents == 38, common_parents

    # Hierarchical aggregation: supported releases -> equal weight within parent -> equal weight across supported parents
    metric_cols = ["dir_pos_longer", "dir_equal", "dir_pos_shorter", "size", "target_rank", "lr"]
    summary_rows = []
    for sc_key, sc_label in SCHEMES:
        sub = rel_df[rel_df["scheme"] == sc_key]
        sup = sub[sub["supported"] == 1]
        par = sup.groupby("parent", sort=True)[metric_cols].mean()
        diff = (par["lr"] - par["target_rank"]).to_numpy(dtype=np.float64)
        ci_lo, ci_hi = boot_ci(diff, seed=42, reps=50000)

        sub_common = sup[sup["target"].isin(common_targets)]
        assert len(sub_common) == 74, (sc_key, len(sub_common))
        par_common = sub_common.groupby("parent", sort=True)[["target_rank", "lr"]].mean()
        assert len(par_common) == 38, (sc_key, len(par_common))
        diff_common = float((par_common["lr"] - par_common["target_rank"]).mean())
        if sc_key == "exact_edges":
            assert abs(diff_common - float(diff.mean())) < 1e-12

        summary_rows.append(
            {
                "scheme": sc_key,
                "label": sc_label,
                "edges": int(sub["edges"].sum()),
                "pos_cov": int(sub["pos_cov"].sum()),
                "neg_cov": int(sub["neg_cov"].sum()),
                "supported_releases": int(len(sup)),
                "supported_parents": int(len(par)),
                "dir_pos_longer": float(par["dir_pos_longer"].mean()),
                "dir_equal": float(par["dir_equal"].mean()),
                "dir_pos_shorter": float(par["dir_pos_shorter"].mean()),
                "size": float(par["size"].mean()),
                "target_rank": float(par["target_rank"].mean()),
                "lr": float(par["lr"].mean()),
                "diff_lr_minus_tr": float(diff.mean()),
                "diff_ci_lo": ci_lo,
                "diff_ci_hi": ci_hi,
                "diff_lr_minus_tr_common74": diff_common,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(base / "weighting24_summary.csv", index=False)
    format_tex_table(summary_df, base.parent / "generated/protocol_weights.tex")

    print(f"Verified assigned_C against decomposition.csv (<1e-12) and brute-force on {len(brute_checked)} small targets.")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
