import numpy as np
PAIR_TOL = 0.02
def assert_direction_balance(loc_pos, loc_neg, max_rel_diff=0.10, tol=0.02):
    loc_pos = np.asarray(loc_pos, dtype=float)
    loc_neg = np.asarray(loc_neg, dtype=float)
    assert len(loc_pos) == len(loc_neg) and len(loc_pos) > 0, "Empty or mismatched pairs"
    rel_diff = np.abs(loc_pos - loc_neg) / np.maximum(np.minimum(loc_pos, loc_neg), 1.0)
    assert np.all(rel_diff <= max_rel_diff + 1e-9), "Caliper violation: pair exceeds 10% relative LOC diff"
    pos_larger_ratio = float(np.mean(loc_pos > loc_neg))
    equal_ratio = float(np.mean(loc_pos == loc_neg))
    effective_size_baseline = pos_larger_ratio + 0.5 * equal_ratio
    assert abs(effective_size_baseline - 0.50) <= tol, (
        f"Residual size leakage detected: size baseline achieves {effective_size_baseline:.4f} instead of 0.500"
    )
    return effective_size_baseline, float(np.max(rel_diff) if len(rel_diff) else 0.0)

def build_balanced_pairs(loc: np.ndarray, y: np.ndarray, max_rel_diff: float = 0.10):
    """Exact historical matcher from run_clean_all.py (do not change selection order)."""
    pos_idx = np.where((y == 1) & (loc > 0))[0]
    neg_idx = np.where((y == 0) & (loc > 0))[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    cand_gt, cand_lt, cand_eq = [], [], []
    for i in pos_idx:
        lp = float(loc[i])
        for j in neg_idx:
            ln = float(loc[j])
            rel = abs(lp - ln) / max(min(lp, ln), 1.0)
            if rel <= max_rel_diff:
                if lp > ln:
                    cand_gt.append((rel, i, j))
                elif lp < ln:
                    cand_lt.append((rel, i, j))
                else:
                    cand_eq.append((0.0, i, j))

    cand_gt.sort(key=lambda x: x[0])
    cand_lt.sort(key=lambda x: x[0])
    used_p, used_n, pairs = set(), set(), []

    for rel, i, j in cand_eq:
        if i not in used_p and j not in used_n:
            used_p.add(i)
            used_n.add(j)
            pairs.append((i, j))

    idx_gt, idx_lt = 0, 0
    while True:
        f_gt = None
        while idx_gt < len(cand_gt):
            rel, i, j = cand_gt[idx_gt]
            idx_gt += 1
            if i not in used_p and j not in used_n:
                f_gt = (i, j)
                break
        if not f_gt:
            break

        f_lt = None
        while idx_lt < len(cand_lt):
            rel, i, j = cand_lt[idx_lt]
            idx_lt += 1
            if i not in used_p and j not in used_n and i != f_gt[0] and j != f_gt[1]:
                f_lt = (i, j)
                break
        if not f_lt:
            break

        used_p.update([f_gt[0], f_lt[0]])
        used_n.update([f_gt[1], f_lt[1]])
        pairs.append(f_gt)
        pairs.append(f_lt)

    if not pairs:
        return np.array([], dtype=int), np.array([], dtype=int)

    p_arr = np.array([p[0] for p in pairs], dtype=int)
    n_arr = np.array([p[1] for p in pairs], dtype=int)
    assert_direction_balance(loc[p_arr], loc[n_arr], max_rel_diff=max_rel_diff, tol=PAIR_TOL)
    return p_arr, n_arr
