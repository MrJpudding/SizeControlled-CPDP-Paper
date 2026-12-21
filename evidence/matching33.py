"""Post-hoc fixed-direction, fixed-sample-size optimal matching control (v33).

Standalone, deterministic, model-blind script. Run from source/evidence/:
    python -X utf8 -B matching33.py

Descriptive post-hoc sensitivity analysis (not pre-registered, non-causal, does not
replace primary 39-parent results). Holds every originally matched positive and its
original length-direction sign (pos>neg, pos==neg, pos<neg) fixed per release, allows
re-selecting any non-duplicate positive-LOC negative in the same release satisfying
10*max <= 11*min and the positive's fixed direction, and minimizes total absolute
LOC distance without consulting model scores.

Inputs (read-only):
  - modules.npz
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json
  - decomposition.csv (for exact <1e-12 cross-check of assigned matching C)

Outputs:
  - matching33_pairs.csv
  - matching33_releases.csv
  - matching33_summary.csv
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


MODELS = [
    ("ManualDown_Size", "size", "Size"),
    ("TargetOnly_MeanRank", "target_rank", "Target rank"),
    ("HDP_Random_LR", "lr", "Random LR"),
]

SCHEMES = [
    ("assigned_C", "Assigned matching (C)"),
    ("fixed_base", "Fixed-dir. opt. (base)"),
    ("fixed_shuf42", "Fixed-dir. opt. (shuf. 42)"),
]


def boot_ci(values: np.ndarray, seed: int = 42, reps: int = 50000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def build_edge_bounds(
    pos_loc: np.ndarray,
    pos_dir: np.ndarray,
    neg_loc_sorted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute [l, h) admissible negative slice in non-decreasing neg_loc_sorted for each positive."""
    a = np.asarray(pos_loc, dtype=np.int64)
    d = np.asarray(pos_dir, dtype=np.int8)
    b = np.asarray(neg_loc_sorted, dtype=np.int64)
    assert np.all(a > 0) and np.all(b > 0)
    assert np.all(b[:-1] <= b[1:])

    m = len(a)
    l_arr = np.empty(m, dtype=np.int64)
    h_arr = np.empty(m, dtype=np.int64)

    m_eq = d == 0
    if np.any(m_eq):
        l_arr[m_eq] = np.searchsorted(b, a[m_eq], side="left")
        h_arr[m_eq] = np.searchsorted(b, a[m_eq], side="right")

    m_gt = d == 1  # lp > ln and 10*lp <= 11*ln
    if np.any(m_gt):
        l_arr[m_gt] = np.searchsorted(b * 11, a[m_gt] * 10, side="left")
        h_arr[m_gt] = np.searchsorted(b, a[m_gt], side="left")

    m_lt = d == -1  # lp < ln and 10*ln <= 11*lp
    if np.any(m_lt):
        l_arr[m_lt] = np.searchsorted(b, a[m_lt], side="right")
        h_arr[m_lt] = np.searchsorted(b * 10, a[m_lt] * 11, side="right")

    assert np.all((d == -1) | (d == 0) | (d == 1))
    return l_arr, h_arr


def solve_fixed_dir_bipartite(
    pos_loc: np.ndarray,
    pos_dir: np.ndarray,
    neg_loc_sorted: np.ndarray,
    orig_neg_col: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Solve fixed-direction, fixed-positive min-total-abs-LOC-distance matching.

    Uses scipy.sparse.csgraph.min_weight_full_bipartite_matching with strictly positive
    edge cost `1 + |pos_loc - neg_loc|`. If orig_neg_col is supplied, explicitly checks
    the original assignment as a feasibility certificate before solving.
    """
    a = np.asarray(pos_loc, dtype=np.int64)
    d = np.asarray(pos_dir, dtype=np.int8)
    b = np.asarray(neg_loc_sorted, dtype=np.int64)
    m = len(a)
    n = len(b)
    assert m > 0 and n >= m

    l_arr, h_arr = build_edge_bounds(a, d, b)
    counts = h_arr - l_arr
    assert np.all(counts > 0), "Infeasible positive with zero admissible negatives"

    # Explicit feasibility certificate from original edges
    orig_dist_cert: int | None = None
    if orig_neg_col is not None:
        oc = np.asarray(orig_neg_col, dtype=np.int64)
        assert len(oc) == m and len(np.unique(oc)) == m
        assert np.all((oc >= l_arr) & (oc < h_arr)), "Original edge violates constraints"
        orig_dist_cert = int(np.abs(a - b[oc]).sum())

    # Compress to active columns while preserving exact relative column ordering
    # (unused zero-degree columns carry no edges).
    diff_mark = np.zeros(n + 1, dtype=np.int64)
    np.add.at(diff_mark, l_arr, 1)
    np.add.at(diff_mark, h_arr, -1)
    active_cols = np.where(np.cumsum(diff_mark[:-1]) > 0)[0]
    n_active = len(active_cols)
    assert n_active >= m

    col_to_active = np.full(n, -1, dtype=np.int64)
    col_to_active[active_cols] = np.arange(n_active, dtype=np.int64)
    # Build CSR row pointer, column indices, and positive weights `1 + |lp - ln|`
    indptr = np.empty(m + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    nnz = int(indptr[-1])

    # Vectorized segment expansion
    row_of_nz = np.repeat(np.arange(m, dtype=np.int64), counts)
    offsets = np.arange(nnz, dtype=np.int64) - np.repeat(indptr[:-1], counts)
    raw_cols = np.repeat(l_arr, counts) + offsets
    act_cols = col_to_active[raw_cols]
    assert np.all(act_cols >= 0)

    lp_nz = a[row_of_nz]
    ln_nz = b[raw_cols]
    abs_diff_nz = np.abs(lp_nz - ln_nz)

    # Verify every constructed edge satisfies positive LOC, exact direction, and 10*max <= 11*min
    assert np.all(np.sign(lp_nz - ln_nz) == d[row_of_nz])
    assert np.all(10 * np.maximum(lp_nz, ln_nz) <= 11 * np.minimum(lp_nz, ln_nz))

    data = (1 + abs_diff_nz).astype(np.float64)
    graph = csr_matrix((data, act_cols, indptr), shape=(m, n_active))

    row_ind, col_ind_act = min_weight_full_bipartite_matching(graph)
    assert len(row_ind) == m
    assert np.array_equal(row_ind, np.arange(m))
    chosen_cols = active_cols[col_ind_act]
    assert len(np.unique(chosen_cols)) == m

    ln_chosen = b[chosen_cols]
    assert np.all(np.sign(a - ln_chosen) == d)
    assert np.all(10 * np.maximum(a, ln_chosen) <= 11 * np.minimum(a, ln_chosen))

    total_dist = int(np.abs(a - ln_chosen).sum())
    if orig_dist_cert is not None:
        assert total_dist <= orig_dist_cert, (total_dist, orig_dist_cert)

    return chosen_cols, total_dist


def solve_fixed_dir_bruteforce(
    pos_loc: np.ndarray,
    pos_dir: np.ndarray,
    neg_loc: np.ndarray,
) -> int:
    """Independent zero-SciPy exact solver for small fixed-direction instances.

    Returns exact minimum total |pos_loc - neg_loc| over all full matchings.
    """
    a = [int(x) for x in pos_loc]
    d = [int(x) for x in pos_dir]
    b = [int(x) for x in neg_loc]
    m = len(a)
    n = len(b)

    adj: list[list[tuple[int, int]]] = []
    for i in range(m):
        lp = a[i]
        di = d[i]
        nbrs = []
        for j in range(n):
            ln = b[j]
            sgn = 1 if lp > ln else (-1 if lp < ln else 0)
            if sgn != di:
                continue
            hi = lp if lp >= ln else ln
            lo = ln if lp >= ln else lp
            if 10 * hi <= 11 * lo:
                nbrs.append((j, hi - lo))
        adj.append(nbrs)

    active_negs = sorted({j for nbrs in adj for j, _ in nbrs})
    neg_bit = {j: (1 << idx) for idx, j in enumerate(active_negs)}
    adj_bits = [[(neg_bit[j], cost) for j, cost in nbrs] for nbrs in adj]

    INF = 1 << 60
    memo: dict[tuple[int, int], int] = {}

    def dfs(i: int, mask: int) -> int:
        if i == m:
            return 0
        key = (i, mask)
        if key in memo:
            return memo[key]
        best = INF
        for bit, cost in adj_bits[i]:
            if not (mask & bit):
                sub = dfs(i + 1, mask | bit)
                if sub < INF and cost + sub < best:
                    best = cost + sub
        memo[key] = best
        return best

    ans = dfs(0, 0)
    assert ans < INF, "Infeasible instance in brute-force verifier"
    return ans


def solve_fixed_dir_dense_lsa(
    pos_loc: np.ndarray,
    pos_dir: np.ndarray,
    neg_loc_sorted: np.ndarray,
) -> int:
    """Independent dense linear_sum_assignment verifier for small/medium instances."""
    a = np.asarray(pos_loc, dtype=np.int64)
    d = np.asarray(pos_dir, dtype=np.int8)
    b = np.asarray(neg_loc_sorted, dtype=np.int64)
    l_arr, h_arr = build_edge_bounds(a, d, b)
    m, n = len(a), len(b)
    big = float(m * (int(max(a.max(), b.max())) + 10) + 1)
    cost = np.full((m, n), big, dtype=np.float64)
    for i in range(m):
        l, h = int(l_arr[i]), int(h_arr[i])
        cost[i, l:h] = np.abs(a[i] - b[l:h]).astype(np.float64)
    r_ind, c_ind = linear_sum_assignment(cost)
    assert len(r_ind) == m
    assert np.all(cost[r_ind, c_ind] < big)
    return int(np.rint(cost[r_ind, c_ind].sum()))


def verify_on_synthetic(seed: int = 202633, n_trials: int = 60) -> int:
    """Verify sparse bipartite solver against zero-SciPy brute-force DFS on random feasible instances."""
    rng = np.random.default_rng(seed)
    checked = 0
    for trial in range(n_trials):
        m = int(rng.integers(1, 8))
        extra_n = int(rng.integers(0, 8))
        # Generate guaranteed-feasible original pairs first, then add extra negatives
        pos_list = []
        dir_list = []
        neg_list = []
        for _ in range(m):
            lp = int(rng.integers(15, 60)) if trial % 2 == 0 else int(rng.integers(10, 200))
            di = int(rng.choice([-1, 0, 1]))
            if di == 0:
                ln = lp
            elif di == 1:
                lo = (10 * lp + 10) // 11
                hi = lp - 1
                if lo <= hi:
                    ln = int(rng.integers(lo, hi + 1))
                else:
                    di = 0
                    ln = lp
            else:
                lo = lp + 1
                hi = (11 * lp) // 10
                if lo <= hi:
                    ln = int(rng.integers(lo, hi + 1))
                else:
                    di = 0
                    ln = lp
            pos_list.append(lp)
            dir_list.append(di)
            neg_list.append(ln)
        for _ in range(extra_n):
            neg_list.append(
                int(rng.integers(15, 60)) if trial % 2 == 0 else int(rng.integers(10, 200))
            )

        a_raw = np.array(pos_list, dtype=np.int64)
        d_raw = np.array(dir_list, dtype=np.int8)
        b_raw = np.array(neg_list, dtype=np.int64)

        # Permute negatives and construct sorted order + certificate indices
        perm_n = rng.permutation(len(b_raw))
        b_perm = b_raw[perm_n]
        ord_b = np.argsort(b_perm, kind="mergesort")
        b_sorted = b_perm[ord_b]
        # Map original negative indices 0..m-1 into b_sorted
        inv_perm = np.empty(len(b_raw), dtype=np.int64)
        inv_perm[perm_n] = np.arange(len(b_raw), dtype=np.int64)
        inv_ord = np.empty(len(b_raw), dtype=np.int64)
        inv_ord[ord_b] = np.arange(len(b_raw), dtype=np.int64)
        orig_cols = inv_ord[inv_perm[:m]]

        _, sp_dist = solve_fixed_dir_bipartite(a_raw, d_raw, b_sorted, orig_neg_col=orig_cols)
        bf_dist = solve_fixed_dir_bruteforce(a_raw, d_raw, b_raw)
        lsa_dist = solve_fixed_dir_dense_lsa(a_raw, d_raw, b_sorted)
        assert sp_dist == bf_dist == lsa_dist, (trial, sp_dist, bf_dist, lsa_dist)
        checked += 1
    return checked


def evaluate_pairs(
    loc_i: np.ndarray,
    scores: dict[str, np.ndarray],
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    expected_dir: np.ndarray,
) -> dict[str, float]:
    """Compute within-release matching metrics on fixed target-level module scores."""
    n_p = len(pos_idx)
    assert n_p > 0
    lp = loc_i[pos_idx]
    ln = loc_i[neg_idx]
    assert np.all(lp > 0) and np.all(ln > 0)
    assert np.all(10 * np.maximum(lp, ln) <= 11 * np.minimum(lp, ln))
    assert np.array_equal(np.sign(lp - ln), expected_dir)
    assert len(np.unique(pos_idx)) == n_p and len(np.unique(neg_idx)) == n_p

    out: dict[str, float] = {
        "pairs": int(n_p),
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


def main() -> None:
    base = Path(__file__).resolve().parent

    # 1. Independent synthetic verification
    n_synth = verify_on_synthetic(seed=202633, n_trials=60)

    # 2. Load sealed inputs (read-only)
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
    real_lsa_checked: list[str] = []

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

        neg_pool = np.where((y == 0) & (loc_i > 0))[0]

        # Original assigned pairs (C)
        pos_c_raw = g["pos_row_idx"].to_numpy(dtype=np.int64)
        neg_c_raw = g["neg_row_idx"].to_numpy(dtype=np.int64)
        assert np.all(y[pos_c_raw] == 1) and np.all(y[neg_c_raw] == 0)
        assert np.all(loc_i[pos_c_raw] > 0) and np.all(loc_i[neg_c_raw] > 0)
        dir_c_raw = np.sign(loc_i[pos_c_raw] - loc_i[neg_c_raw]).astype(np.int8)

        # Stable deterministic ordering of fixed positives: (loc_pos, orig_dir, pos_row_idx)
        ord_pos = np.lexsort((pos_c_raw, dir_c_raw, loc_i[pos_c_raw]))
        pos_c = pos_c_raw[ord_pos]
        neg_c = neg_c_raw[ord_pos]
        dir_c = dir_c_raw[ord_pos]
        lp_c = loc_i[pos_c]

        res_c = evaluate_pairs(loc_i, scores, pos_c, neg_c, dir_c)
        orig_dist = int(res_c["total_abs_loc_diff"])
        orig_neg_set = set(neg_c.tolist())

        # Cross-check assigned_C against decomposition.csv to < 1e-12
        for m_key, col, _ in MODELS:
            ref_c = decomp_map[(key, m_key)]
            got_c = res_c[col]
            assert abs(got_c - ref_c) < 1e-12, (key, m_key, got_c, ref_c)

        # --- Scheme 2: Fixed-direction optimal matching (base stable (LOC, row_idx) order) ---
        ord_n_base = np.argsort(loc_i[neg_pool], kind="mergesort")
        neg_base_sorted = neg_pool[ord_n_base]
        neg_base_loc = loc_i[neg_base_sorted]
        row_to_base_col = {int(r_idx): c_i for c_i, r_idx in enumerate(neg_base_sorted.tolist())}
        orig_cols_base = np.array([row_to_base_col[int(r_idx)] for r_idx in neg_c.tolist()], dtype=np.int64)

        chosen_base_cols, dist_base = solve_fixed_dir_bipartite(
            lp_c, dir_c, neg_base_loc, orig_neg_col=orig_cols_base
        )
        neg_opt_base = neg_base_sorted[chosen_base_cols]
        res_base = evaluate_pairs(loc_i, scores, pos_c, neg_opt_base, dir_c)
        assert int(res_base["total_abs_loc_diff"]) == dist_base
        assert dist_base <= orig_dist

        # Independent small-instance checks on real releases
        l_chk, h_chk = build_edge_bounds(lp_c, dir_c, neg_base_loc)
        diff_m = np.zeros(len(neg_base_loc) + 1, dtype=np.int64)
        np.add.at(diff_m, l_chk, 1)
        np.add.at(diff_m, h_chk, -1)
        n_act_real = int((np.cumsum(diff_m[:-1]) > 0).sum())
        if len(pos_c) <= 10 and n_act_real <= 18:
            bf_d = solve_fixed_dir_bruteforce(lp_c, dir_c, neg_base_loc)
            assert dist_base == bf_d, (key, dist_base, bf_d)
            real_bf_checked.append(key)
        if len(pos_c) <= 100 and len(neg_base_loc) <= 500:
            lsa_d = solve_fixed_dir_dense_lsa(lp_c, dir_c, neg_base_loc)
            assert dist_base == lsa_d, (key, dist_base, lsa_d)
            real_lsa_checked.append(key)

        # --- Scheme 3: Fixed-direction optimal matching (equal-LOC negatives shuffled, seed 42) ---
        rand_n = shuf_rng.random(len(neg_pool))
        ord_n_shuf = np.lexsort((rand_n, loc_i[neg_pool]))
        neg_shuf_sorted = neg_pool[ord_n_shuf]
        neg_shuf_loc = loc_i[neg_shuf_sorted]
        assert np.array_equal(neg_shuf_loc, neg_base_loc)
        row_to_shuf_col = {int(r_idx): c_i for c_i, r_idx in enumerate(neg_shuf_sorted.tolist())}
        orig_cols_shuf = np.array([row_to_shuf_col[int(r_idx)] for r_idx in neg_c.tolist()], dtype=np.int64)

        chosen_shuf_cols, dist_shuf = solve_fixed_dir_bipartite(
            lp_c, dir_c, neg_shuf_loc, orig_neg_col=orig_cols_shuf
        )
        assert dist_shuf == dist_base, (key, dist_shuf, dist_base)
        neg_opt_shuf = neg_shuf_sorted[chosen_shuf_cols]
        res_shuf = evaluate_pairs(loc_i, scores, pos_c, neg_opt_shuf, dir_c)
        assert int(res_shuf["total_abs_loc_diff"]) == dist_shuf

        # Record release-level stats and exact swap vs same-set re-pairing decomposition
        n_pos_longer = int((dir_c == 1).sum())
        n_equal = int((dir_c == 0).sum())
        n_pos_shorter = int((dir_c == -1).sum())

        for sc_key, n_arr, r in [
            ("assigned_C", neg_c, res_c),
            ("fixed_base", neg_opt_base, res_base),
            ("fixed_shuf42", neg_opt_shuf, res_shuf),
        ]:
            new_set = set(n_arr.tolist())
            swapped_in_set = len(new_set - orig_neg_set)
            pair_changed = n_arr != neg_c
            in_orig_set = np.array([int(x) in orig_neg_set for x in n_arr.tolist()], dtype=bool)
            swapped_in_pairs = int((pair_changed & (~in_orig_set)).sum())
            same_set_repaired = int((pair_changed & in_orig_set).sum())
            loc_changed = int((loc_i[n_arr] != loc_i[neg_c]).sum())
            assert swapped_in_pairs == swapped_in_set
            assert swapped_in_pairs + same_set_repaired == int(pair_changed.sum())
            # Exact algebraic size invariance under fixed direction
            assert abs(r["size"] - res_c["size"]) < 1e-15, (key, sc_key, r["size"], res_c["size"])

            release_rows.append(
                {
                    "scheme": sc_key,
                    "target": key,
                    "parent": parent,
                    "pairs": int(r["pairs"]),
                    "n_pos_longer": n_pos_longer,
                    "n_equal": n_equal,
                    "n_pos_shorter": n_pos_shorter,
                    "orig_total_abs_loc_diff": orig_dist,
                    "total_abs_loc_diff": int(r["total_abs_loc_diff"]),
                    "abs_loc_diff_reduction": orig_dist - int(r["total_abs_loc_diff"]),
                    "is_orig_already_optimal": int(int(r["total_abs_loc_diff"]) == orig_dist),
                    "neg_set_swapped_in": swapped_in_set,
                    "pair_changes_total": int(pair_changed.sum()),
                    "pair_changes_swapped_in": swapped_in_pairs,
                    "pair_changes_same_set_repaired": same_set_repaired,
                    "pair_changes_loc_changed": loc_changed,
                    "dir_pos_longer": r["dir_pos_longer"],
                    "dir_equal": r["dir_equal"],
                    "dir_pos_shorter": r["dir_pos_shorter"],
                    "size": r["size"],
                    "target_rank": r["target_rank"],
                    "lr": r["lr"],
                    "lr_minus_tr": r["lr"] - r["target_rank"],
                }
            )

        # Save pair-level assignment index ledger (aligned across all 3 schemes per positive)
        for idx_k in range(len(pos_c)):
            p_i = int(pos_c[idx_k])
            lp_k = int(loc_i[p_i])
            d_k = int(dir_c[idx_k])
            no_i = int(neg_c[idx_k])
            nb_i = int(neg_opt_base[idx_k])
            ns_i = int(neg_opt_shuf[idx_k])
            pair_rows.append(
                {
                    "family": fam,
                    "project": pr,
                    "target": key,
                    "parent": parent,
                    "pair_idx": idx_k,
                    "pos_row_idx": p_i,
                    "loc_pos": lp_k,
                    "orig_dir": d_k,
                    "orig_neg_row_idx": no_i,
                    "orig_loc_neg": int(loc_i[no_i]),
                    "orig_abs_loc_diff": abs(lp_k - int(loc_i[no_i])),
                    "base_neg_row_idx": nb_i,
                    "base_loc_neg": int(loc_i[nb_i]),
                    "base_abs_loc_diff": abs(lp_k - int(loc_i[nb_i])),
                    "base_pair_changed": int(nb_i != no_i),
                    "base_neg_swapped_in": int(nb_i not in orig_neg_set),
                    "base_same_set_repaired": int((nb_i != no_i) and (nb_i in orig_neg_set)),
                    "shuf42_neg_row_idx": ns_i,
                    "shuf42_loc_neg": int(loc_i[ns_i]),
                    "shuf42_abs_loc_diff": abs(lp_k - int(loc_i[ns_i])),
                    "shuf42_pair_changed": int(ns_i != no_i),
                    "shuf42_neg_swapped_in": int(ns_i not in orig_neg_set),
                    "shuf42_same_set_repaired": int((ns_i != no_i) and (ns_i in orig_neg_set)),
                }
            )

    pairs_df = pd.DataFrame(pair_rows)
    assert len(pairs_df) == 15428
    assert pairs_df["target"].nunique() == 75
    assert pairs_df["parent"].nunique() == 39
    pairs_df.to_csv(base / "matching33_pairs.csv", index=False)

    rel_df = pd.DataFrame(release_rows)
    assert len(rel_df) == 225
    rel_df.to_csv(base / "matching33_releases.csv", index=False)

    # 3. Release-first, then 39-parent equal-weighted summary + paired parent-cluster bootstrap vs C
    metric_cols = ["dir_pos_longer", "dir_equal", "dir_pos_shorter", "size", "target_rank", "lr"]
    par_tables: dict[str, pd.DataFrame] = {}
    for sc_key, _ in SCHEMES:
        sub = rel_df[rel_df["scheme"] == sc_key]
        assert len(sub) == 75 and int(sub["pairs"].sum()) == 15428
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
        orig_loc_tot = int(sub["orig_total_abs_loc_diff"].sum())

        diff = (par["lr"] - par["target_rank"]).to_numpy(dtype=np.float64)
        ci_lo, ci_hi = boot_ci(diff, seed=42, reps=50000)
        lr_lo, lr_hi = boot_ci(par["lr"].to_numpy(dtype=np.float64), seed=42, reps=50000)
        tr_lo, tr_hi = boot_ci(par["target_rank"].to_numpy(dtype=np.float64), seed=42, reps=50000)
        sz_lo, sz_hi = boot_ci(par["size"].to_numpy(dtype=np.float64), seed=42, reps=50000)

        if sc_key == "assigned_C":
            d_sz = d_sz_lo = d_sz_hi = 0.0
            d_lr = d_lr_lo = d_lr_hi = 0.0
            d_tr = d_tr_lo = d_tr_hi = 0.0
            d_gap = d_gap_lo = d_gap_hi = 0.0
        else:
            v_sz = (par["size"] - par_c["size"]).to_numpy(dtype=np.float64)
            v_lr = (par["lr"] - par_c["lr"]).to_numpy(dtype=np.float64)
            v_tr = (par["target_rank"] - par_c["target_rank"]).to_numpy(dtype=np.float64)
            v_gap = diff - gap_c
            d_sz = float(v_sz.mean())
            d_sz_lo, d_sz_hi = boot_ci(v_sz, seed=42, reps=50000)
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
                "supported_releases": int(len(sub)),
                "supported_parents": int(len(par)),
                "pairs": pairs_tot,
                "total_abs_loc_diff": abs_loc_tot,
                "mean_abs_loc_diff": abs_loc_tot / pairs_tot,
                "abs_loc_diff_reduction": orig_loc_tot - abs_loc_tot,
                "releases_dist_improved": int((sub["abs_loc_diff_reduction"] > 0).sum()),
                "releases_orig_optimal": int((sub["abs_loc_diff_reduction"] == 0).sum()),
                "neg_set_swapped_in": int(sub["neg_set_swapped_in"].sum()),
                "pair_changes_total": int(sub["pair_changes_total"].sum()),
                "pair_changes_swapped_in": int(sub["pair_changes_swapped_in"].sum()),
                "pair_changes_same_set_repaired": int(sub["pair_changes_same_set_repaired"].sum()),
                "pair_changes_loc_changed": int(sub["pair_changes_loc_changed"].sum()),
                "releases_neg_set_changed": int((sub["neg_set_swapped_in"] > 0).sum()),
                "releases_pair_changed": int((sub["pair_changes_total"] > 0).sum()),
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
                "diff_vs_C_size": d_sz,
                "diff_vs_C_size_ci_lo": d_sz_lo,
                "diff_vs_C_size_ci_hi": d_sz_hi,
                "diff_vs_C_tr": d_tr,
                "diff_vs_C_tr_ci_lo": d_tr_lo,
                "diff_vs_C_tr_ci_hi": d_tr_hi,
                "diff_vs_C_lr": d_lr,
                "diff_vs_C_lr_ci_lo": d_lr_lo,
                "diff_vs_C_lr_ci_hi": d_lr_hi,
                "diff_vs_C_gap": d_gap,
                "diff_vs_C_gap_ci_lo": d_gap_lo,
                "diff_vs_C_gap_ci_hi": d_gap_hi,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(base / "matching33_summary.csv", index=False)

    print(
        f"Verified fixed-direction bipartite solver on {n_synth} synthetic instances, "
        f"{len(real_bf_checked)} small real releases by zero-SciPy brute force ({', '.join(real_bf_checked)}), "
        f"and {len(real_lsa_checked)} real releases by dense linear_sum_assignment."
    )
    cols_1 = [
        "scheme",
        "pairs",
        "total_abs_loc_diff",
        "abs_loc_diff_reduction",
        "releases_dist_improved",
        "neg_set_swapped_in",
        "pair_changes_total",
        "pair_changes_same_set_repaired",
        "pair_changes_loc_changed",
    ]
    print("\nDistance and assignment changes:")
    print(summary_df[cols_1].to_string(index=False))

    cols_2 = [
        "scheme",
        "size",
        "target_rank",
        "lr",
        "diff_lr_minus_tr",
        "diff_ci_lo",
        "diff_ci_hi",
    ]
    print("\n39-parent equal-weighted concordances and LR - Rank:")
    print(summary_df[cols_2].to_string(index=False))

    cols_3 = [
        "scheme",
        "diff_vs_C_tr",
        "diff_vs_C_tr_ci_lo",
        "diff_vs_C_tr_ci_hi",
        "diff_vs_C_lr",
        "diff_vs_C_lr_ci_lo",
        "diff_vs_C_lr_ci_hi",
        "diff_vs_C_gap",
        "diff_vs_C_gap_ci_lo",
        "diff_vs_C_gap_ci_hi",
    ]
    print("\nPaired 39-parent differences vs assigned_C (50,000 reps, seed 42):")
    print(summary_df[cols_3].to_string(index=False))


if __name__ == "__main__":
    main()
