"""Pre-specified model-blind optimal matching control (v25).

Standalone, deterministic script. Run from source/evidence/:
    python -X utf8 -B matching25.py

Inputs (read-only):
  - modules.npz
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json
  - decomposition.csv (for exact <1e-12 cross-check of assigned matching C)

Outputs:
  - matching25_pairs.csv
  - matching25_summary.csv
  - ../generated/matching25.tex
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
    ("assigned_C", "Assigned matching (C)"),
    ("opt_base", "Optimal matching (base)"),
    ("opt_shuf42", "Optimal matching (shuf. 42)"),
]


def boot_ci(values: np.ndarray, seed: int = 42, reps: int = 50000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def solve_noncrossing_dp(
    pos_loc: np.ndarray,
    neg_loc: np.ndarray,
) -> tuple[list[tuple[int, int]], int, int]:
    """Exact max-cardinality, min-total-abs-LOC-distance 1-to-1 matching via non-crossing DP.

    Requires pos_loc and neg_loc to be sorted in non-decreasing order of positive integer LOC.
    Fixed deterministic backtracking tie-break priority from (m, n) to (0, 0):
        Match (i-1, j-1) > Skip positive (i-1, j) > Skip negative (i, j-1).

    Returns (matched_sorted_index_pairs, cardinality, total_abs_loc_diff).
    """
    a = np.asarray(pos_loc, dtype=np.int64)
    b = np.asarray(neg_loc, dtype=np.int64)
    m = len(a)
    n = len(b)
    if m == 0 or n == 0:
        return [], 0, 0
    assert np.all(a > 0) and np.all(b > 0)
    assert np.all(a[:-1] <= a[1:]) and np.all(b[:-1] <= b[1:])

    # Exact integer caliper: 10 * max(a, b) <= 11 * min(a, b)
    # <=> 10 * a <= 11 * b  AND  10 * b <= 11 * a
    l_all = np.searchsorted(b * 11, a * 10, side="left")
    h_all = np.searchsorted(b * 10, a * 11, side="right")

    # Compute strict upper bound on total possible absolute distance across any matching
    elig = l_all < h_all
    if not np.any(elig):
        return [], 0, 0

    max_per_pos = np.maximum(
        np.abs(a[elig] - b[l_all[elig]]),
        np.abs(a[elig] - b[h_all[elig] - 1]),
    )
    big = int(max_per_pos.sum()) + 1
    assert m * big < (1 << 62), f"int64 overflow risk: m={m}, big={big}"

    dp_prev = np.zeros(n + 1, dtype=np.int64)
    choice = np.empty((m + 1, n + 1), dtype=np.uint8)
    choice[0, :] = 0

    for i in range(1, m + 1):
        l = int(l_all[i - 1])
        h = int(h_all[i - 1])
        base = dp_prev.copy()
        ch = np.ones(n + 1, dtype=np.uint8)  # 1 = skipP
        if l < h:
            cand = dp_prev[l:h] + (big - np.abs(a[i - 1] - b[l:h]))
            cur = base[l + 1 : h + 1]
            take_match = cand >= cur  # Match > SkipP on ties
            base[l + 1 : h + 1] = np.where(take_match, cand, cur)
            ch[l + 1 : h + 1] = np.where(take_match, 2, 1)
        row = np.maximum.accumulate(base)
        use_skip_n = base < row  # Match/SkipP > SkipN on ties
        ch[use_skip_n] = 0
        choice[i] = ch
        dp_prev = row

    pairs: list[tuple[int, int]] = []
    i, j = m, n
    while i > 0 and j > 0:
        c = int(choice[i, j])
        if c == 2:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif c == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    card = len(pairs)
    dist = 0
    prev_pi = -1
    prev_nj = -1
    for pi, nj in pairs:
        assert pi > prev_pi and nj > prev_nj
        prev_pi, prev_nj = pi, nj
        lp, ln = int(a[pi]), int(b[nj])
        hi = lp if lp >= ln else ln
        lo = ln if lp >= ln else lp
        assert 10 * hi <= 11 * lo
        dist += hi - lo

    assert card * big - dist == int(dp_prev[n]), (card, dist, big, int(dp_prev[n]))
    return pairs, card, dist


def solve_bruteforce_exact(pos_loc: np.ndarray, neg_loc: np.ndarray) -> tuple[int, int]:
    """Independent exhaustive solver without any sorting or non-crossing assumption.

    Returns (max_cardinality, min_total_abs_loc_distance) over all valid 1-to-1 matchings.
    """
    a = [int(x) for x in pos_loc]
    b = [int(x) for x in neg_loc]
    m = len(a)
    n = len(b)

    adj: list[list[tuple[int, int]]] = []
    for i in range(m):
        lp = a[i]
        nbrs = []
        for j in range(n):
            ln = b[j]
            hi = lp if lp >= ln else ln
            lo = ln if lp >= ln else lp
            if 10 * hi <= 11 * lo:
                nbrs.append((j, hi - lo))
        adj.append(nbrs)

    # Memoize by (pos_idx, used_neg_mask_of_active_negatives)
    active_negs = sorted({j for nbrs in adj for j, _ in nbrs})
    neg_bit = {j: (1 << idx) for idx, j in enumerate(active_negs)}
    adj_bits = [[(neg_bit[j], cost) for j, cost in nbrs] for nbrs in adj]

    memo: dict[tuple[int, int], tuple[int, int]] = {}

    def dfs(i: int, mask: int) -> tuple[int, int]:
        if i == m:
            return (0, 0)
        key = (i, mask)
        if key in memo:
            return memo[key]
        # Option 1: skip positive i
        best_c, best_neg_d = dfs(i + 1, mask)
        # Option 2: match positive i with any unused eligible negative
        for bit, cost in adj_bits[i]:
            if not (mask & bit):
                c, neg_d = dfs(i + 1, mask | bit)
                cand_c = c + 1
                cand_neg_d = neg_d - cost
                if cand_c > best_c or (cand_c == best_c and cand_neg_d > best_neg_d):
                    best_c, best_neg_d = cand_c, cand_neg_d
        memo[key] = (best_c, best_neg_d)
        return best_c, best_neg_d

    c_opt, neg_d_opt = dfs(0, 0)
    return c_opt, -neg_d_opt


def verify_dp_on_synthetic(seed: int = 12345, n_trials: int = 60) -> int:
    """Verify non-crossing DP against unordered brute-force solver on random small instances."""
    rng = np.random.default_rng(seed)
    checked = 0
    for trial in range(n_trials):
        m = int(rng.integers(1, 9))
        n = int(rng.integers(1, 9))
        # Mix narrow (dense caliper + ties) and wide LOC ranges
        if trial % 2 == 0:
            a_raw = rng.integers(10, 22, size=m, dtype=np.int64)
            b_raw = rng.integers(10, 22, size=n, dtype=np.int64)
        else:
            a_raw = rng.integers(1, 120, size=m, dtype=np.int64)
            b_raw = rng.integers(1, 120, size=n, dtype=np.int64)

        bf_card, bf_dist = solve_bruteforce_exact(a_raw, b_raw)
        a_sorted = np.sort(a_raw)
        b_sorted = np.sort(b_raw)
        _, dp_card, dp_dist = solve_noncrossing_dp(a_sorted, b_sorted)
        assert (dp_card, dp_dist) == (bf_card, bf_dist), (
            trial,
            a_raw,
            b_raw,
            (dp_card, dp_dist),
            (bf_card, bf_dist),
        )
        checked += 1
    return checked


def evaluate_pairs(
    loc_i: np.ndarray,
    scores: dict[str, np.ndarray],
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
) -> dict[str, float]:
    """Compute within-release matching metrics on fixed target-level module scores."""
    n_p = len(pos_idx)
    assert n_p > 0
    lp = loc_i[pos_idx]
    ln = loc_i[neg_idx]
    assert np.all(lp > 0) and np.all(ln > 0)
    assert np.all(10 * np.maximum(lp, ln) <= 11 * np.minimum(lp, ln))
    assert len(np.unique(pos_idx)) == n_p and len(np.unique(neg_idx)) == n_p

    out: dict[str, float] = {
        "pairs": int(n_p),
        "pos_cov": int(n_p),
        "neg_cov": int(n_p),
        "total_abs_loc_diff": int(np.abs(lp - ln).sum()),
        "dir_pos_longer": float((lp > ln).mean()),
        "dir_equal": float((lp == ln).mean()),
        "dir_pos_shorter": float((lp < ln).mean()),
    }
    for _, col, _ in MODELS:
        sc = scores[col]
        wins = 0.5 + 0.5 * np.sign(sc[pos_idx] - sc[neg_idx])
        out[col] = float(wins.mean())
    return out


def format_tex_table(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Write a compact publication-ready LaTeX table matching protocol_weights.tex style."""
    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Model-blind optimal one-to-one matching control across all 75 releases (39 parents).}",
        r"\label{t:matching25}\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        r"Protocol & Pairs & Mean $|\Delta\mathrm{LOC}|$ & $> / = / <$ (\%) & Size & Rank & Random LR & $\Delta$ (pp) & 95\% CI (pp)\\\midrule",
    ]
    for row in summary_df.itertuples(index=False):
        dirs = (
            f"{100 * row.dir_pos_longer:.1f} / "
            f"{100 * row.dir_equal:.1f} / "
            f"{100 * row.dir_pos_shorter:.1f}"
        )
        delta_pp = f"{100 * row.diff_lr_minus_tr:+.3f}"
        ci_pp = f"[{100 * row.diff_ci_lo:+.2f}, {100 * row.diff_ci_hi:+.2f}]"
        lines.append(
            f"{row.label} & {int(row.pairs):,} & {row.mean_abs_loc_diff:.3f} & {dirs} & "
            f"{row.size:.4f} & {row.target_rank:.4f} & {row.lr:.4f} & {delta_pp} & {ci_pp}\\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"All three protocols are one-to-one matchings on the same fixed cached target-level module scores under the exact integer caliper $10\max \le 11\min$ with positive LOC and ties scored $0.5$, supporting all 75 releases and 39 parents (unique positives $=$ unique negatives $=$ Pairs). "
        r"Optimal matching maximizes release-level cardinality and secondarily minimizes total $|\mathrm{LOC}_{\mathrm{pos}} - \mathrm{LOC}_{\mathrm{neg}}|$ without consulting model scores, enforcing neither directional balance nor equal-length priority; base uses stable $(\mathrm{LOC},\,\text{row index})$ order and shuf.\ 42 randomly permutes equal-LOC row order within each release and class (seed 42). "
        r"Mean $|\Delta\mathrm{LOC}|$ is total absolute LOC distance divided by Pairs. "
        r"Direction shares and concordances average within each release, equally across releases per parent, then equally across 39 parents; $\Delta$ is Random LR minus target mean rank (Rank) in percentage points with paired parent bootstrap 95\% intervals (50,000 replicates, seed 42).\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    base = Path(__file__).resolve().parent

    # 1. Synthetic brute-force verification of non-crossing DP
    n_synth = verify_dp_on_synthetic(seed=12345, n_trials=60)

    # 2. Load sealed inputs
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

    shuf_rng = np.random.default_rng(42)

    pair_rows: list[dict[str, object]] = []
    release_rows: list[dict[str, object]] = []
    real_bf_checked: list[str] = []

    total_pos_pool = 0
    total_neg_pool = 0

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

        pos_pool = np.where((y == 1) & (loc_i > 0))[0]
        neg_pool = np.where((y == 0) & (loc_i > 0))[0]
        total_pos_pool += int(len(pos_pool))
        total_neg_pool += int(len(neg_pool))

        # --- Scheme 1: Original assigned matching (C) ---
        pos_c = g["pos_row_idx"].to_numpy(dtype=np.int64)
        neg_c = g["neg_row_idx"].to_numpy(dtype=np.int64)
        assert np.all(y[pos_c] == 1) and np.all(y[neg_c] == 0)
        res_c = evaluate_pairs(loc_i, scores, pos_c, neg_c)

        # Cross-check assigned_C against decomposition.csv to < 1e-12
        for m_key, col, _ in MODELS:
            ref_c = decomp_map[(key, m_key)]
            got_c = res_c[col]
            assert abs(got_c - ref_c) < 1e-12, (key, m_key, got_c, ref_c)

        # --- Scheme 2: Optimal matching (base stable (LOC, row_idx) order) ---
        # pos_pool and neg_pool are already in ascending original row_idx order.
        ord_p_base = np.argsort(loc_i[pos_pool], kind="mergesort")
        ord_n_base = np.argsort(loc_i[neg_pool], kind="mergesort")
        pos_base_sorted = pos_pool[ord_p_base]
        neg_base_sorted = neg_pool[ord_n_base]

        pairs_base_idx, card_base, dist_base = solve_noncrossing_dp(
            loc_i[pos_base_sorted], loc_i[neg_base_sorted]
        )
        pos_opt_base = np.array([pos_base_sorted[pi] for pi, _ in pairs_base_idx], dtype=np.int64)
        neg_opt_base = np.array([neg_base_sorted[nj] for _, nj in pairs_base_idx], dtype=np.int64)
        res_base = evaluate_pairs(loc_i, scores, pos_opt_base, neg_opt_base)
        assert res_base["pairs"] == card_base and res_base["total_abs_loc_diff"] == dist_base
        assert card_base >= res_c["pairs"], (key, card_base, res_c["pairs"])

        # Brute-force exact verification on small real releases (active negatives <= 16)
        if len(pos_pool) <= 12:
            # Count active negatives (with at least one eligible positive)
            lp_v = loc_i[pos_pool][:, None]
            ln_v = loc_i[neg_pool][None, :]
            active_n = int(
                (10 * np.maximum(lp_v, ln_v) <= 11 * np.minimum(lp_v, ln_v)).any(axis=0).sum()
            )
            if active_n <= 18:
                bf_c, bf_d = solve_bruteforce_exact(loc_i[pos_pool], loc_i[neg_pool])
                assert (card_base, dist_base) == (bf_c, bf_d), (
                    key,
                    (card_base, dist_base),
                    (bf_c, bf_d),
                )
                real_bf_checked.append(key)

        # --- Scheme 3: Optimal matching (equal-LOC shuffled, seed 42) ---
        rand_p = shuf_rng.random(len(pos_pool))
        rand_n = shuf_rng.random(len(neg_pool))
        ord_p_shuf = np.lexsort((rand_p, loc_i[pos_pool]))
        ord_n_shuf = np.lexsort((rand_n, loc_i[neg_pool]))
        pos_shuf_sorted = pos_pool[ord_p_shuf]
        neg_shuf_sorted = neg_pool[ord_n_shuf]
        assert np.array_equal(loc_i[pos_shuf_sorted], loc_i[pos_base_sorted])
        assert np.array_equal(loc_i[neg_shuf_sorted], loc_i[neg_base_sorted])

        pairs_shuf_idx, card_shuf, dist_shuf = solve_noncrossing_dp(
            loc_i[pos_shuf_sorted], loc_i[neg_shuf_sorted]
        )
        assert (card_shuf, dist_shuf) == (card_base, dist_base), (
            key,
            (card_shuf, dist_shuf),
            (card_base, dist_base),
        )
        pos_opt_shuf = np.array([pos_shuf_sorted[pi] for pi, _ in pairs_shuf_idx], dtype=np.int64)
        neg_opt_shuf = np.array([neg_shuf_sorted[nj] for _, nj in pairs_shuf_idx], dtype=np.int64)
        res_shuf = evaluate_pairs(loc_i, scores, pos_opt_shuf, neg_opt_shuf)

        scheme_data = [
            ("assigned_C", pos_c, neg_c, res_c),
            ("opt_base", pos_opt_base, neg_opt_base, res_base),
            ("opt_shuf42", pos_opt_shuf, neg_opt_shuf, res_shuf),
        ]

        for sc_key, p_arr, n_arr, r in scheme_data:
            release_rows.append(
                {
                    "scheme": sc_key,
                    "target": key,
                    "parent": parent,
                    "pairs": r["pairs"],
                    "pos_cov": r["pos_cov"],
                    "neg_cov": r["neg_cov"],
                    "total_abs_loc_diff": r["total_abs_loc_diff"],
                    "dir_pos_longer": r["dir_pos_longer"],
                    "dir_equal": r["dir_equal"],
                    "dir_pos_shorter": r["dir_pos_shorter"],
                    "size": r["size"],
                    "target_rank": r["target_rank"],
                    "lr": r["lr"],
                }
            )
            for idx_k, (pr_i, nr_i) in enumerate(zip(p_arr.tolist(), n_arr.tolist())):
                lp_k = int(loc_i[pr_i])
                ln_k = int(loc_i[nr_i])
                pair_rows.append(
                    {
                        "scheme": sc_key,
                        "family": fam,
                        "project": pr,
                        "target": key,
                        "parent": parent,
                        "pair_idx": idx_k,
                        "pos_row_idx": pr_i,
                        "neg_row_idx": nr_i,
                        "loc_pos": lp_k,
                        "loc_neg": ln_k,
                        "abs_loc_diff": abs(lp_k - ln_k),
                    }
                )

    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(base / "matching25_pairs.csv", index=False)

    rel_df = pd.DataFrame(release_rows)
    metric_cols = ["dir_pos_longer", "dir_equal", "dir_pos_shorter", "size", "target_rank", "lr"]

    # Compute parent-level tables for all schemes first (for paired vs-C comparisons)
    par_tables: dict[str, pd.DataFrame] = {}
    for sc_key, _ in SCHEMES:
        sub = rel_df[rel_df["scheme"] == sc_key]
        assert len(sub) == 75
        par = sub.groupby("parent", sort=True)[metric_cols].mean()
        assert len(par) == 39
        par_tables[sc_key] = par

    par_c = par_tables["assigned_C"]
    gap_c = (par_c["lr"] - par_c["target_rank"]).to_numpy(dtype=np.float64)

    summary_rows = []
    for sc_key, sc_label in SCHEMES:
        sub = rel_df[rel_df["scheme"] == sc_key]
        par = par_tables[sc_key]
        pairs_tot = int(sub["pairs"].sum())
        abs_loc_tot = int(sub["total_abs_loc_diff"].sum())

        diff = (par["lr"] - par["target_rank"]).to_numpy(dtype=np.float64)
        ci_lo, ci_hi = boot_ci(diff, seed=42, reps=50000)
        lr_lo, lr_hi = boot_ci(par["lr"].to_numpy(dtype=np.float64), seed=42, reps=50000)
        tr_lo, tr_hi = boot_ci(par["target_rank"].to_numpy(dtype=np.float64), seed=42, reps=50000)
        sz_lo, sz_hi = boot_ci(par["size"].to_numpy(dtype=np.float64), seed=42, reps=50000)

        if sc_key == "assigned_C":
            d_lr, d_lr_lo, d_lr_hi = 0.0, 0.0, 0.0
            d_tr, d_tr_lo, d_tr_hi = 0.0, 0.0, 0.0
            d_gap, d_gap_lo, d_gap_hi = 0.0, 0.0, 0.0
        else:
            v_lr = (par["lr"] - par_c["lr"]).to_numpy(dtype=np.float64)
            v_tr = (par["target_rank"] - par_c["target_rank"]).to_numpy(dtype=np.float64)
            v_gap = diff - gap_c
            d_lr = float(v_lr.mean())
            d_lr_lo, d_lr_hi = boot_ci(v_lr, seed=42, reps=50000)
            d_tr = float(v_tr.mean())
            d_tr_lo, d_tr_hi = boot_ci(v_tr, seed=42, reps=50000)
            d_gap = float(v_gap.mean())
            d_gap_lo, d_gap_hi = boot_ci(v_gap, seed=42, reps=50000)

        summary_rows.append(
            {
                "scheme": sc_key,
                "label": sc_label,
                "pairs": pairs_tot,
                "pos_cov": int(sub["pos_cov"].sum()),
                "neg_cov": int(sub["neg_cov"].sum()),
                "pos_cov_pct": 100.0 * pairs_tot / total_pos_pool,
                "neg_cov_pct": 100.0 * pairs_tot / total_neg_pool,
                "supported_releases": int(len(sub)),
                "supported_parents": int(len(par)),
                "total_abs_loc_diff": abs_loc_tot,
                "mean_abs_loc_diff": abs_loc_tot / pairs_tot,
                "dir_pos_longer": float(par["dir_pos_longer"].mean()),
                "dir_equal": float(par["dir_equal"].mean()),
                "dir_pos_shorter": float(par["dir_pos_shorter"].mean()),
                "size": float(par["size"].mean()),
                "size_ci_lo": sz_lo,
                "size_ci_hi": sz_hi,
                "target_rank": float(par["target_rank"].mean()),
                "tr_ci_lo": tr_lo,
                "tr_ci_hi": tr_hi,
                "lr": float(par["lr"].mean()),
                "lr_ci_lo": lr_lo,
                "lr_ci_hi": lr_hi,
                "diff_lr_minus_tr": float(diff.mean()),
                "diff_ci_lo": ci_lo,
                "diff_ci_hi": ci_hi,
                "diff_vs_C_lr": d_lr,
                "diff_vs_C_lr_ci_lo": d_lr_lo,
                "diff_vs_C_lr_ci_hi": d_lr_hi,
                "diff_vs_C_tr": d_tr,
                "diff_vs_C_tr_ci_lo": d_tr_lo,
                "diff_vs_C_tr_ci_hi": d_tr_hi,
                "diff_vs_C_gap": d_gap,
                "diff_vs_C_gap_ci_lo": d_gap_lo,
                "diff_vs_C_gap_ci_hi": d_gap_hi,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(base / "matching25_summary.csv", index=False)
    format_tex_table(summary_df, base.parent / "generated/matching25.tex")

    print(
        f"Verified non-crossing DP on {n_synth} synthetic instances and "
        f"{len(real_bf_checked)} small real releases ({', '.join(real_bf_checked)})."
    )
    print(f"Positive-LOC pools: {total_pos_pool:,} positives, {total_neg_pool:,} negatives.")
    cols_show = [
        "scheme",
        "pairs",
        "total_abs_loc_diff",
        "mean_abs_loc_diff",
        "dir_pos_longer",
        "dir_equal",
        "dir_pos_shorter",
        "size",
        "target_rank",
        "lr",
        "diff_lr_minus_tr",
        "diff_ci_lo",
        "diff_ci_hi",
    ]
    print(summary_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
