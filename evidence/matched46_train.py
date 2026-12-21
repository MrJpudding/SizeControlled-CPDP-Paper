"""Standalone reproducible training script for v46 raw matched-feature experiment.

Reads external cleaned ARFF matrices and edges.csv via --data-dir (never bundled
in the distribution archive; reproducible from raw 75-release tables using
evidence/hdp/prepare.py) and freezes per-module ensemble scores, per-edge
summaries, and training metadata strictly following evidence/matched46_protocol.txt.

Run from source/evidence/ (requires scikit-learn; verify.py does NOT invoke this
script and runs matched46.py strictly offline on the frozen outputs):
    python -X utf8 -B matched46_train.py --data-dir <path_to_arff_dir>

Outputs (written to source/evidence/):
    - matched46_scores.npz  (frozen int64 doubled-midrank ensemble sums + float64 mean ranks,
                             full 1,645-edge set and single-/multi-feature strata, sources, metadata)
    - matched46_edges.csv   (9,870 rows: 1,645 edges x 6 conditions with per-edge A/E/B/C/ties/rho/const)
    - matched46_meta.json   (versions, hyperparameters, input hashes, fit-reuse stats, warnings/failures)
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, spearmanr
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LUCENE_MEMBERS = {"AEEEM/LC", "PROMISE/lucene-2.0", "PROMISE/lucene-2.2", "PROMISE/lucene-2.4"}
LUCENE_PARENT = "apache_lucene"
INPUT_REPRS = ("raw", "rank", "resid")
MODELS = ("LR", "RF")
MATCH_TOKEN_RE = re.compile(r"^m(\d+)-m(\d+)\([^)]*\)$")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_doubled_midranks(arr: np.ndarray) -> np.ndarray:
    """Return exact int64 2 * 1-based average midranks (ties preserved exactly)."""
    a = np.asarray(arr)
    n = int(len(a))
    order = np.argsort(a, kind="mergesort")
    sv = a[order]
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        out[order[i:j]] = (i + 1) + j
        i = j
    return out


def centered_doubled_ranks_int(arr: np.ndarray) -> list[int]:
    """Return exact Python-int centered doubled midranks: 2 * r_i - (N + 1)."""
    r2 = exact_doubled_midranks(arr)
    n = int(len(r2))
    shift = n + 1
    out = [int(v) - shift for v in r2.tolist()]
    assert sum(out) == 0
    return out


def exact_rank_div_n(arr: np.ndarray) -> np.ndarray:
    """Exact midrank / N via Fraction(2*r_i, 2*N) so exact ties stay bit-for-bit identical."""
    r2 = exact_doubled_midranks(arr)
    n = int(len(r2))
    denom = 2 * n
    uniq = sorted(set(r2.tolist()))
    cmap = {v: float(Fraction(v, denom)) for v in uniq}
    return np.array([cmap[int(v)] for v in r2.tolist()], dtype=np.float64)


def exact_rank_ols_residual_col(
    loc_centered_int: list[int],
    loc_sxx: int,
    col: np.ndarray,
) -> tuple[np.ndarray, int, int, int]:
    """Exact rational OLS residual of (rank(col)/N) on (rank(LOC)/N) with intercept.

    Returns (residual_float64, is_zero_var, float_tie_collisions, float_order_inversions).
    """
    n = len(loc_centered_int)
    Y = centered_doubled_ranks_int(col)
    if loc_sxx == 0:
        K = Y
        denom = 2 * n
    else:
        Sxy = sum(x * y for x, y in zip(loc_centered_int, Y))
        K = [y * loc_sxx - x * Sxy for x, y in zip(loc_centered_int, Y)]
        denom = 2 * n * loc_sxx

    uniq_K = sorted(set(K))
    if len(uniq_K) <= 1:
        return np.zeros(n, dtype=np.float64), 1, 0, 0

    k_to_f = {k: float(Fraction(k, denom)) for k in uniq_K}
    f_vals = [k_to_f[k] for k in uniq_K]
    collisions = len(uniq_K) - len(set(f_vals))
    inversions = sum(1 for i in range(len(f_vals) - 1) if f_vals[i] >= f_vals[i + 1])
    res = np.array([k_to_f[k] for k in K], dtype=np.float64)
    return res, 0, collisions, inversions


def run_unit_tests() -> None:
    """Verify exact integer/rational preprocessing invariants on synthetic edge cases."""
    r2 = exact_doubled_midranks(np.array([3.0, 1.0, 3.0, 2.0]))
    assert r2.tolist() == [7, 2, 7, 4]

    loc_c = centered_doubled_ranks_int(np.array([10, 20, 30, 40, 50]))
    sxx = sum(x * x for x in loc_c)
    # Exact monotone function of LOC -> identically zero residual (zero variance preserved)
    res_lin, zv_lin, c1, inv1 = exact_rank_ols_residual_col(loc_c, sxx, np.array([2.0, 4.0, 6.0, 8.0, 10.0]))
    assert zv_lin == 1 and c1 == 0 and inv1 == 0 and np.all(res_lin == 0.0)
    # Constant column -> identically zero residual
    res_con, zv_con, _, _ = exact_rank_ols_residual_col(loc_c, sxx, np.array([5.0, 5.0, 5.0, 5.0, 5.0]))
    assert zv_con == 1 and np.all(res_con == 0.0)
    # Constant LOC -> falls back to centered rank/N
    loc_0 = centered_doubled_ranks_int(np.array([10, 10, 10, 10]))
    res_l0, zv_l0, _, _ = exact_rank_ols_residual_col(loc_0, 0, np.array([1.0, 3.0, 3.0, 9.0]))
    assert zv_l0 == 0 and res_l0[1] == res_l0[2] and res_l0[0] < res_l0[1] < res_l0[3]


def load_arff(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse an HDP-prepared ARFF file and enforce strict m0..m_{d-1}, class schema."""
    attrs: list[str] = []
    data_start: int | None = None
    lines = path.read_text(encoding="ascii").splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("@attribute"):
            parts = s.split()
            attrs.append(parts[1])
        elif low == "@data":
            data_start = i + 1
            break
    assert data_start is not None, f"Missing @data in {path.name}"
    assert attrs[-1] == "class", f"Unexpected final attribute in {path.name}: {attrs[-1]}"
    feat_names = attrs[:-1]
    assert feat_names == [f"m{j}" for j in range(len(feat_names))], f"Unexpected attr order in {path.name}"

    rows = [ln.split(",") for ln in lines[data_start:] if ln.strip()]
    ncols = len(feat_names)
    assert all(len(r) == ncols + 1 for r in rows), f"Malformed row length in {path.name}"
    X = np.array([[float(v) for v in r[:-1]] for r in rows], dtype=np.float64)
    labels = [r[-1].strip() for r in rows]
    assert all(lb in ("buggy", "clean") for lb in labels), f"Unexpected class label in {path.name}"
    y = np.array([1 if lb == "buggy" else 0 for lb in labels], dtype=np.int64)
    return X, y, feat_names


def auc_panel25(s: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray) -> float:
    n = int(len(pos_idx))
    m = int(len(neg_idx))
    assert n > 0 and m > 0
    return float((rankdata(np.r_[s[pos_idx], s[neg_idx]])[:n].sum() - n * (n + 1) / 2.0) / (n * m))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    if len(np.unique(x)) <= 1 or len(np.unique(y)) <= 1:
        return float("nan"), 1
    rho = float(spearmanr(x, y).statistic)
    if not math.isfinite(rho):
        return float("nan"), 1
    return rho, 0


def parse_matches(matches_str: str, expected_nmatch: int, src_d: int, tgt_d: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    toks = str(matches_str).split("|")
    assert len(toks) == expected_nmatch, (matches_str, expected_nmatch)
    scols: list[int] = []
    tcols: list[int] = []
    for tok in toks:
        mo = MATCH_TOKEN_RE.match(tok)
        assert mo is not None, f"Bad match token: {tok}"
        sc = int(mo.group(1))
        tc = int(mo.group(2))
        assert 0 <= sc < src_d and 0 <= tc < tgt_d, (tok, src_d, tgt_d)
        scols.append(sc)
        tcols.append(tc)
    return tuple(scols), tuple(tcols)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing the 75 prepared ARFF files and edges.csv (see evidence/hdp/prepare.py).",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()

    run_unit_tests()

    ev = Path(__file__).resolve().parent
    p_mod = ev / "modules.npz"
    p_fg = ev / "feature_groups.npz"
    p_idx = ev / "native44_index.csv"
    p_man = ev / "inputs/p04/p0_4_rerun_manifest_sha256.json"
    p_pairs = ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv"
    p_proto = ev / "matched46_protocol.txt"

    M = np.load(p_mod)
    FG = np.load(p_fg)
    idx_df = pd.read_csv(p_idx)
    pm: dict[str, str] = json.loads(p_man.read_text(encoding="utf8"))["corrected_parent_mapping"]
    pairs = pd.read_csv(p_pairs, float_precision="round_trip")

    targets = sorted(pm.keys())
    assert len(targets) == 75 and len(set(pm.values())) == 39
    assert {k for k, p in pm.items() if p == LUCENE_PARENT} == LUCENE_MEMBERS
    assert len(idx_df) == 2916 and np.array_equal(idx_df["id"].to_numpy(), np.arange(2916))
    assert len(pairs) == 15428

    # Verify external edges.csv matches native44_index.csv
    p_edges = data_dir / "edges.csv"
    ext_edges = pd.read_csv(p_edges, header=None, names=["source", "target"])
    assert ext_edges.equals(idx_df[["source", "target"]]), "External edges.csv does not match native44_index.csv"
    expected_legal = {
        (s, t)
        for s in targets
        for t in targets
        if s.split("/", 1)[0] != t.split("/", 1)[0] and pm[s] != pm[t]
    }
    assert set(zip(idx_df["source"], idx_df["target"])) == expected_legal

    # 1. Load, verify, and cache all 3 unlabeled representations across all 75 releases BEFORE fitting
    X_cache: dict[str, dict[str, np.ndarray]] = {r: {} for r in INPUT_REPRS}
    y_by_rel: dict[str, np.ndarray] = {}
    loc_by_rel: dict[str, np.ndarray] = {}
    ncols_by_rel: dict[str, int] = {}
    arff_sha256: dict[str, str] = {}

    tot_modules = 0
    tot_cols = 0
    zero_var_counts = {r: 0 for r in INPUT_REPRS}
    resid_float_collisions = 0
    resid_float_inversions = 0
    loc_const_releases = 0

    for t in targets:
        arff_path = data_dir / (t.replace("/", "__") + ".arff")
        assert arff_path.is_file(), f"Missing ARFF for {t}"
        arff_sha256[t] = sha256_file(arff_path)

        X_raw, y_arff, _ = load_arff(arff_path)
        y_mod = M[f"{t}/y"].ravel().astype(np.int64)
        loc_mod = M[f"{t}/ManualDown_Size"].ravel()
        assert len(y_arff) == len(y_mod) and np.array_equal(y_arff, y_mod), f"y mismatch on {t}"
        assert np.all(np.isfinite(X_raw)) and np.all(np.isfinite(loc_mod)) and np.all(loc_mod > 0), t
        assert set(np.unique(y_arff).tolist()) == {0, 1}, t

        # Verify (LOC, X) group IDs match feature_groups.npz
        grp = np.unique(np.column_stack((loc_mod, X_raw)), axis=0, return_inverse=True)[1].ravel()
        assert np.array_equal(grp, FG[t].ravel()), f"feature_groups mismatch on {t}"

        n_mod, d_col = X_raw.shape
        tot_modules += n_mod
        tot_cols += d_col
        ncols_by_rel[t] = d_col
        y_by_rel[t] = y_arff
        loc_by_rel[t] = loc_mod.astype(np.int64)

        loc_c = centered_doubled_ranks_int(loc_mod)
        loc_sxx = sum(x * x for x in loc_c)
        if loc_sxx == 0:
            loc_const_releases += 1

        X_rank = np.empty_like(X_raw)
        X_resid = np.empty_like(X_raw)
        for j in range(d_col):
            col = X_raw[:, j]
            if float(np.ptp(col)) == 0.0:
                zero_var_counts["raw"] += 1
            rc = exact_rank_div_n(col)
            if float(np.ptp(rc)) == 0.0:
                zero_var_counts["rank"] += 1
            ec, zv_e, coll_e, inv_e = exact_rank_ols_residual_col(loc_c, loc_sxx, col)
            zero_var_counts["resid"] += zv_e
            resid_float_collisions += coll_e
            resid_float_inversions += inv_e
            X_rank[:, j] = rc
            X_resid[:, j] = ec

        X_cache["raw"][t] = X_raw
        X_cache["rank"][t] = X_rank
        X_cache["resid"][t] = X_resid

    assert tot_modules == 129962
    assert resid_float_collisions == 0 and resid_float_inversions == 0

    # Precompute stage indices per target for per-edge summary table
    pair_groups = {f"{f}/{p}": g for (f, p), g in pairs.groupby(["family", "project"], sort=True)}
    stage_idx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for t in targets:
        y = y_by_rel[t]
        loc = loc_by_rel[t]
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
        stage_idx[t] = (a, b, e_pos, e_neg, h, z)

    # 2. Filter to exact 1,645 nmatch > 0 edges and parse column matches
    sh = idx_df[idx_df["nmatch"] > 0].copy()
    assert len(sh) == 1645
    assert int((sh["nmatch"] == 1).sum()) == 998
    assert int((sh["nmatch"] >= 2).sum()) == 647

    edge_specs: list[tuple[int, str, str, int, tuple[int, ...], tuple[int, ...]]] = []
    for r in sh.itertuples(index=False):
        scols, tcols = parse_matches(
            str(r.matches), int(r.nmatch), ncols_by_rel[str(r.source)], ncols_by_rel[str(r.target)]
        )
        edge_specs.append((int(r.id), str(r.source), str(r.target), int(r.nmatch), scols, tcols))

    # 3. Fit with exact reuse keyed by (input_repr, source, ordered src_cols) and score all 1,645 edges
    fit_cache: dict[tuple[str, str, tuple[int, ...]], tuple[StandardScaler, LogisticRegression, RandomForestClassifier, int]] = {}
    fit_warnings: list[dict[str, object]] = []
    fit_failures: list[dict[str, object]] = []

    conditions = [f"{m}_{r}" for m in MODELS for r in INPUT_REPRS]
    sum2r_all: dict[tuple[str, str], np.ndarray] = {
        (t, cond): np.zeros(len(y_by_rel[t]), dtype=np.int64) for t in targets for cond in conditions
    }
    sum2r_1feat: dict[tuple[str, str], np.ndarray] = {
        (t, cond): np.zeros(len(y_by_rel[t]), dtype=np.int64) for t in targets for cond in conditions
    }
    sum2r_mfeat: dict[tuple[str, str], np.ndarray] = {
        (t, cond): np.zeros(len(y_by_rel[t]), dtype=np.int64) for t in targets for cond in conditions
    }
    sources_all: dict[str, list[str]] = {t: [] for t in targets}
    sources_1feat: dict[str, list[str]] = {t: [] for t in targets}
    sources_mfeat: dict[str, list[str]] = {t: [] for t in targets}

    for eid, s, t, nmatch, _, _ in edge_specs:
        sources_all[t].append(s)
        if nmatch == 1:
            sources_1feat[t].append(s)
        else:
            sources_mfeat[t].append(s)

    assert all(len(sources_all[t]) >= 9 for t in targets)
    assert all(len(sources_1feat[t]) >= 1 for t in targets)
    assert all(len(sources_mfeat[t]) >= 1 for t in targets)

    edge_rows: list[dict[str, object]] = []
    const_counts_strict = {cond: 0 for cond in conditions}
    const_counts_tol = {cond: 0 for cond in conditions}
    lr_max_iter_obs = {r: 0 for r in INPUT_REPRS}
    unique_fit_keys_by_repr = {r: 0 for r in INPUT_REPRS}

    for repr_name in INPUT_REPRS:
        for eid, s, t, nmatch, scols, tcols in edge_specs:
            fkey = (repr_name, s, scols)
            reused = int(fkey in fit_cache)
            if not reused:
                unique_fit_keys_by_repr[repr_name] += 1
                Xs = X_cache[repr_name][s][:, list(scols)]
                ys = y_by_rel[s]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    scaler = StandardScaler()
                    Xs_sc = scaler.fit_transform(Xs)

                    lr = LogisticRegression(C=1, solver="lbfgs", max_iter=2000, random_state=42)
                    lr.fit(Xs_sc, ys)

                    rf = RandomForestClassifier(
                        n_estimators=64,
                        max_depth=6,
                        min_samples_leaf=10,
                        max_features=1.0,
                        n_jobs=1,
                        random_state=42,
                    )
                    rf.fit(Xs_sc, ys)

                    for w in caught:
                        fit_warnings.append(
                            {
                                "input_repr": repr_name,
                                "source": s,
                                "src_cols": list(scols),
                                "category": w.category.__name__,
                                "message": str(w.message),
                            }
                        )
                n_iter_lr = int(lr.n_iter_[0])
                lr_max_iter_obs[repr_name] = max(lr_max_iter_obs[repr_name], n_iter_lr)
                fit_cache[fkey] = (scaler, lr, rf, n_iter_lr)
            else:
                scaler, lr, rf, n_iter_lr = fit_cache[fkey]

            Xt = X_cache[repr_name][t][:, list(tcols)]
            Xt_sc = scaler.transform(Xt)
            a, b, e_pos, e_neg, h, z = stage_idx[t]
            loc_t = loc_by_rel[t]

            for m_name, clf in (("LR", lr), ("RF", rf)):
                cond = f"{m_name}_{repr_name}"
                pos_idx = list(clf.classes_).index(1)
                p = clf.predict_proba(Xt_sc)[:, pos_idx].astype(np.float64)
                assert len(p) == len(loc_t) and np.all(np.isfinite(p)), (eid, cond)

                r2 = exact_doubled_midranks(p)
                assert np.all(np.abs(r2.astype(np.float64) - 2.0 * rankdata(p, method="average")) < 1e-12)

                sum2r_all[(t, cond)] += r2
                if nmatch == 1:
                    sum2r_1feat[(t, cond)] += r2
                else:
                    sum2r_mfeat[(t, cond)] += r2

                n_uniq = int(len(np.unique(p)))
                is_const = int(n_uniq <= 1)
                is_const_tol = int(float(np.ptp(p)) <= 1e-12)
                const_counts_strict[cond] += is_const
                const_counts_tol[cond] += is_const_tol

                A_e = auc_panel25(r2, a, b)
                E_e = auc_panel25(r2, e_pos, e_neg)
                B_e = auc_panel25(r2, h, z)
                C_e = float((np.sign(r2[h] - r2[z]).mean() + 1.0) / 2.0)
                ties_C_e = int((r2[h] == r2[z]).sum())
                rho_e, rho_undef_e = safe_spearman(loc_t, r2)

                edge_rows.append(
                    {
                        "id": eid,
                        "source": s,
                        "target": t,
                        "parent": pm[t],
                        "nmatch": nmatch,
                        "is_multi": int(nmatch >= 2),
                        "input_repr": repr_name,
                        "model": m_name,
                        "condition": cond,
                        "is_constant": is_const,
                        "is_const_tol1e12": is_const_tol,
                        "n_unique_probs": n_uniq,
                        "A": A_e,
                        "E": E_e,
                        "B": B_e,
                        "C": C_e,
                        "ties_C": ties_C_e,
                        "rho_size": rho_e,
                        "rho_undefined": rho_undef_e,
                        "fit_reused": reused,
                        "lr_n_iter": n_iter_lr if m_name == "LR" else -1,
                    }
                )

    assert len(fit_failures) == 0

    # 4. Freeze module-level ensemble scores, edge summary CSV, and metadata JSON
    npz_payload: dict[str, object] = {}
    for t in targets:
        n_t = len(y_by_rel[t])
        k_all = len(sources_all[t])
        k_1f = len(sources_1feat[t])
        k_mf = len(sources_mfeat[t])
        npz_payload[f"{t}/sources"] = np.array(sources_all[t], dtype="<U64")
        npz_payload[f"{t}/sources_1feat"] = np.array(sources_1feat[t], dtype="<U64")
        npz_payload[f"{t}/sources_mfeat"] = np.array(sources_mfeat[t], dtype="<U64")
        for cond in conditions:
            s_all = sum2r_all[(t, cond)]
            s_1f = sum2r_1feat[(t, cond)]
            s_mf = sum2r_mfeat[(t, cond)]
            assert np.array_equal(s_all, s_1f + s_mf), (t, cond)
            npz_payload[f"{t}/{cond}_sum2r"] = s_all
            npz_payload[f"{t}/{cond}_mean_rank"] = s_all.astype(np.float64) / (2.0 * n_t * k_all)
            npz_payload[f"{t}/{cond}_1feat_sum2r"] = s_1f
            npz_payload[f"{t}/{cond}_mfeat_sum2r"] = s_mf

    meta = {
        "protocol": "v46_posthoc_raw_matched_feature_classifier_and_representation_stress_test",
        "protocol_file": "matched46_protocol.txt",
        "scope_disclaimer": (
            "Swaps classifier family and input representation on the authors' frozen 1,645-edge HDP "
            "matched-feature support (GainRatio, KS matching, and source selection unchanged). Not a "
            "native algorithm ranking, not mixed into the frozen 9-rule or 28-entry panels, and "
            "supports neither complete size removal nor causal inference."
        ),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "models": {
            "LR": {
                "class": "sklearn.linear_model.LogisticRegression",
                "params": {"C": 1, "solver": "lbfgs", "max_iter": 2000, "random_state": 42, "class_weight": None},
            },
            "RF": {
                "class": "sklearn.ensemble.RandomForestClassifier",
                "params": {
                    "n_estimators": 64,
                    "max_depth": 6,
                    "min_samples_leaf": 10,
                    "max_features": 1.0,
                    "n_jobs": 1,
                    "random_state": 42,
                    "class_weight": None,
                },
            },
        },
        "scaler": "sklearn.preprocessing.StandardScaler (fitted strictly on source matched columns only)",
        "input_representations": {
            "raw": "raw cleaned matched columns from prepared ARFF tables (reproducible via evidence/hdp/prepare.py)",
            "rank": "per-release, per-column exact average midrank divided by N (ties preserved bit-for-bit via Fraction)",
            "resid": "per-release, per-column exact OLS residual with intercept of rank/N on LOC rank/N via exact integer numerator K_i = Y_i*Sxx - X_i*Sxy mapped via Fraction(K_i, 2*N*Sxx); zero variance retained as constant 0.0",
        },
        "data_verification": {
            "n_releases": len(targets),
            "n_parents": len(set(pm.values())),
            "n_modules": tot_modules,
            "n_total_feature_columns": tot_cols,
            "all_arff_y_matched_modules_npz": True,
            "all_arff_loc_x_groups_matched_feature_groups_npz": True,
            "edges_csv_matched_native44_index": True,
            "loc_const_releases": loc_const_releases,
            "zero_var_columns": zero_var_counts,
            "resid_float_tie_collisions": resid_float_collisions,
            "resid_float_order_inversions": resid_float_inversions,
        },
        "edge_support": {
            "n_total_legal_edges": 2916,
            "n_shared_edges": 1645,
            "n_single_feature_edges": 998,
            "n_multi_feature_edges": 647,
            "min_sources_per_target_all": min(len(v) for v in sources_all.values()),
            "min_sources_per_target_1feat": min(len(v) for v in sources_1feat.values()),
            "min_sources_per_target_mfeat": min(len(v) for v in sources_mfeat.values()),
            "targets_covered_all": sum(1 for v in sources_all.values() if len(v) > 0),
            "targets_covered_1feat": sum(1 for v in sources_1feat.values() if len(v) > 0),
            "targets_covered_mfeat": sum(1 for v in sources_mfeat.values() if len(v) > 0),
        },
        "fit_stats": {
            "unique_fit_keys_by_repr": unique_fit_keys_by_repr,
            "total_unique_fits_per_model": sum(unique_fit_keys_by_repr.values()),
            "lr_max_iter_observed": lr_max_iter_obs,
            "n_fit_warnings": len(fit_warnings),
            "fit_warnings": fit_warnings,
            "n_fit_failures": len(fit_failures),
            "fit_failures": fit_failures,
            "constant_edges_strict": const_counts_strict,
            "constant_edges_tol1e12": const_counts_tol,
        },
        "bundled_input_sha256": {
            "modules.npz": sha256_file(p_mod),
            "feature_groups.npz": sha256_file(p_fg),
            "native44_index.csv": sha256_file(p_idx),
            "inputs/p04/p0_4_rerun_manifest_sha256.json": sha256_file(p_man),
            "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv": sha256_file(p_pairs),
            "matched46_protocol.txt": sha256_file(p_proto),
        },
        "external_arff_sha256": arff_sha256,
        "external_edges_csv_sha256": sha256_file(p_edges),
    }

    meta_json = json.dumps(meta, indent=2, sort_keys=True)
    npz_payload["__meta__"] = np.array(meta_json)

    np.savez_compressed(ev / "matched46_scores.npz", **npz_payload)
    pd.DataFrame(edge_rows).to_csv(ev / "matched46_edges.csv", index=False)
    (ev / "matched46_meta.json").write_text(meta_json + "\n", encoding="utf8")

    print(
        f"Trained and froze v46 raw matched-feature experiment (sklearn {sklearn.__version__}, "
        f"Python {sys.version.split()[0]}): 75 releases, 39 parents, 1,645 edges "
        f"(998 1-feat, 647 multi-feat); unique fit keys={unique_fit_keys_by_repr}; "
        f"warnings={len(fit_warnings)}, failures={len(fit_failures)}; "
        f"LR max_iter={lr_max_iter_obs}; constant edges={const_counts_strict}"
    )


if __name__ == "__main__":
    main()
