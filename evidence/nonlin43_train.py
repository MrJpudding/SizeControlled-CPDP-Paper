"""Standalone reproducible training script for v43 nonlinear mechanism stress test.

POST-HOC PROTOCOL SPECIFICATION (fixed in advance; no hyperparameter tuning or selection):
- Status: Post-hoc functional-form mechanism stress test on existing size-correlated
  aggregate signals (addressing GPT M1 and Claude P0-2). Contrasts a shallow nonlinear
  axis-aligned decision tree (`Nonlin_Tree_D4`) against a same-input, same-condition
  linear logistic reference (`Linear_LR_Ref`) across all 75 legacy releases, 39
  corrected parent projects, and 2,916 valid cross-family, cross-parent directed edges.
  Strictly a diagnostic functional-form stress test -- NOT a new CPDP algorithm, NOT
  native HDP, NOT independent low-size-correlation evidence (v41 rank-OLS residual
  controls remain preserved separately), and NOT part of the original nine cached rules.
- Inputs (strictly bundled, read-only, target-unsupervised):
  * `modules.npz`: `<target>/TargetOnly_MeanRank`, `<target>/ManualDown_Size`, `<target>/y`
  * `additional25.npz`: `<target>/SingleMetric_Complexity`, `<target>/ManualDown_Size`, `<target>/y`
  * `feature_groups.npz`: bundled exact cleaned-feature-vector group IDs used to verify
    that both inputs are invariant within every identical cleaned-feature group (including
    all 2,999 mixed-label groups across 38 releases; 0 label dependence).
  * `inputs/p04/p0_4_rerun_manifest_sha256.json`: `corrected_parent_mapping` (75 releases,
    39 parents, merging AEEEM/LC and PROMISE/lucene-2.0, 2.2, 2.4 under `apache_lucene`).
  * `ks_edges42.csv` and `panel25_counts.csv`: cross-check of exact 2,916 valid directed edges.
  * Provenance verification: `TargetOnly_MeanRank` is the within-release mean of unlabeled
    column-wise average ranks across cleaned static features; `SingleMetric_Complexity`
    is selected by static column-name matching without label access. Neither `HDP_Random_LR`
    nor any target label or target matching status is ever used as an input.
- Feature preprocessing (unlabeled, independently per release and per column):
  * Within each release k (all N_k modules; verified all 129,962 modules have LOC > 0),
    each input column is mapped to average rank (midrank, preserving ties) divided by N_k:
        X_k[:, 0] = rankdata(TargetOnly_MeanRank_k, method="average") / N_k
        X_k[:, 1] = rankdata(SingleMetric_Complexity_k, method="average") / N_k
- Models (each of the 75 source releases fitted ONCE and reused across its legal targets):
  * Nonlinear tree: DecisionTreeClassifier(max_depth=4, min_samples_leaf=10,
    random_state=42, criterion="gini") -- no resampling, no class balancing.
  * Linear reference: LogisticRegression(C=1, solver="lbfgs", max_iter=1000,
    random_state=42) -- no resampling, no class balancing.
  * Fitted on source (X_s, y_s) only; target labels never touch fitting, tuning, or
    source filtering.
- Prediction and exact doubled-rank integer ensembling:
  * Predict positive-class probability p_{s->t} on target X_t for every legal source s
    (fam(s) != fam(t) and parent(s) != parent(t); 2,916 edges total; 0 same-family,
    0 same-parent).
  * Constant single-source predictions are included without dropping; exact constant-edge
    counts are logged in `nonlin43_sources.csv` and `nonlin43_meta.json`.
  * Within each target t, convert each legal source's p_{s->t} to exact doubled average
    ranks (2 * midrank in integer range [2, 2*N_t]) and sum as int64 across all K_t legal
    sources: S_i = sum_s (2 * r_i(s -> t)). This eliminates floating-point summation order
    artifacts while preserving exact tie structure; normalized float64 mean percentile
    ranks S_i / (2 * N_t * K_t) are saved alongside for auditing.

Run from source/evidence/ (requires scikit-learn; verify.py does NOT invoke this script
and runs strictly offline on the frozen artifacts produced here):
    python -X utf8 -B nonlin43_train.py

Outputs:
  - nonlin43_scores.npz  (frozen int64 doubled-rank sums, float64 mean ranks, source lists, metadata)
  - nonlin43_sources.csv (75 rows: per-target legal source lists, constant-edge & fit stats)
  - nonlin43_meta.json   (library versions, hyperparameters, input SHA-256s, audit summary)
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

LUCENE_MEMBERS = {"AEEEM/LC", "PROMISE/lucene-2.0", "PROMISE/lucene-2.2", "PROMISE/lucene-2.4"}
LUCENE_PARENT = "apache_lucene"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doubled_midranks(arr: np.ndarray) -> np.ndarray:
    """Return exact 2 * average_rank (1-based) as int64, preserving ties."""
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


def verify_group_invariance(groups: np.ndarray, values: np.ndarray) -> int:
    """Return count of within-identical-feature-group value mismatches (must be 0)."""
    order = np.argsort(groups, kind="mergesort")
    gs = groups[order]
    vs = values[order]
    same = gs[1:] == gs[:-1]
    return int(np.sum(vs[1:][same] != vs[:-1][same]))


def main() -> None:
    ev = Path(__file__).resolve().parent
    p_mod = ev / "modules.npz"
    p_add = ev / "additional25.npz"
    p_fg = ev / "feature_groups.npz"
    p_man = ev / "inputs/p04/p0_4_rerun_manifest_sha256.json"
    p_ks = ev / "ks_edges42.csv"
    p_p25 = ev / "panel25_counts.csv"

    M = np.load(p_mod)
    A25 = np.load(p_add)
    FG = np.load(p_fg)
    pm: dict[str, str] = json.loads(p_man.read_text(encoding="utf8"))["corrected_parent_mapping"]
    ks_edges = pd.read_csv(p_ks, float_precision="round_trip")
    p25_cnt = pd.read_csv(p_p25, float_precision="round_trip")
    p25_cnt["target"] = p25_cnt["family"] + "/" + p25_cnt["project"]
    p25_pca = p25_cnt.loc[p25_cnt["model"] == "HDP_PCA"].set_index("target")

    # 1. Verify corpus structure and Lucene parent mapping
    targets = sorted(pm.keys())
    assert len(targets) == 75 and len(set(pm.values())) == 39
    lucene_actual = {k for k, p in pm.items() if p == LUCENE_PARENT}
    assert lucene_actual == LUCENE_MEMBERS, f"Lucene mapping mismatch: {lucene_actual}"

    # 2. Verify inputs are finite, LOC>0, target-unsupervised (invariant within feature groups),
    #    and build unlabeled within-release midrank/N features independently per column/release
    X_by_rel: dict[str, np.ndarray] = {}
    y_by_rel: dict[str, np.ndarray] = {}
    tot_modules = 0
    tr_group_mism = 0
    cc_group_mism = 0

    for k in targets:
        y = M[f"{k}/y"].ravel().astype(np.int64)
        loc = M[f"{k}/ManualDown_Size"].ravel()
        assert np.array_equal(y, A25[f"{k}/y"].ravel().astype(np.int64)), k
        assert np.array_equal(loc, A25[f"{k}/ManualDown_Size"].ravel()), k
        assert np.all(np.isfinite(loc)) and np.all(loc > 0), k
        assert set(np.unique(y).tolist()) == {0, 1}, k

        tr = M[f"{k}/TargetOnly_MeanRank"].ravel().astype(np.float64)
        cc = A25[f"{k}/SingleMetric_Complexity"].ravel().astype(np.float64)
        assert np.all(np.isfinite(tr)) and np.all(np.isfinite(cc)), k
        assert len(tr) == len(y) and len(cc) == len(y), k

        g_ids = FG[k].ravel()
        assert len(g_ids) == len(y), k
        tr_group_mism += verify_group_invariance(g_ids, tr)
        cc_group_mism += verify_group_invariance(g_ids, cc)

        n = len(y)
        tot_modules += n
        f1 = rankdata(tr, method="average") / float(n)
        f2 = rankdata(cc, method="average") / float(n)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2)), k
        X_by_rel[k] = np.column_stack([f1, f2])
        y_by_rel[k] = y

    assert tot_modules == 129962
    assert tr_group_mism == 0 and cc_group_mism == 0

    # 3. Fit each source release ONCE and reuse across all its legal targets
    tree_models: dict[str, DecisionTreeClassifier] = {}
    lr_models: dict[str, LogisticRegression] = {}
    src_stats: dict[str, dict[str, int]] = {}
    fit_warnings: list[str] = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for s in targets:
            dt = DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=10,
                random_state=42,
                criterion="gini",
            )
            dt.fit(X_by_rel[s], y_by_rel[s])
            pos_dt = list(dt.classes_).index(1)
            dt_train_u = int(len(np.unique(dt.predict_proba(X_by_rel[s])[:, pos_dt])))

            lr = LogisticRegression(
                C=1,
                solver="lbfgs",
                max_iter=1000,
                random_state=42,
            )
            lr.fit(X_by_rel[s], y_by_rel[s])
            pos_lr = list(lr.classes_).index(1)
            lr_train_u = int(len(np.unique(lr.predict_proba(X_by_rel[s])[:, pos_lr])))

            tree_models[s] = dt
            lr_models[s] = lr
            src_stats[s] = {
                "src_tree_n_leaves": int(dt.get_n_leaves()),
                "src_tree_depth": int(dt.get_depth()),
                "src_tree_const_train": int(dt_train_u <= 1),
                "src_lr_n_iter": int(lr.n_iter_[0]),
                "src_lr_const_train": int(lr_train_u <= 1),
            }
        fit_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]

    assert len(fit_warnings) == 0, f"Unexpected fitting warnings: {fit_warnings}"

    # 4. Predict on every target across all legal cross-family, cross-parent sources
    expected_edge_set = set(zip(ks_edges["source"].tolist(), ks_edges["target"].tolist()))
    assert len(expected_edge_set) == 2916

    observed_edges: set[tuple[str, str]] = set()
    same_family_total = 0
    same_parent_total = 0
    tree_const_edges_total = 0
    lr_const_edges_total = 0
    tree_const_tol_total = 0
    lr_const_tol_total = 0

    npz_payload: dict[str, object] = {}
    source_rows: list[dict[str, object]] = []

    for t in targets:
        tf = t.split("/", 1)[0]
        tp = pm[t]
        srcs = [s for s in targets if s.split("/", 1)[0] != tf and pm[s] != tp]
        assert len(srcs) == int(p25_pca.loc[t, "new_n"]), (t, len(srcs))

        # Explicit no-same-family and no-same-parent assertions
        sf_cnt = sum(1 for s in srcs if s.split("/", 1)[0] == tf)
        sp_cnt = sum(1 for s in srcs if pm[s] == tp)
        assert sf_cnt == 0 and sp_cnt == 0, (t, sf_cnt, sp_cnt)
        same_family_total += sf_cnt
        same_parent_total += sp_cnt

        n_t = int(len(y_by_rel[t]))
        k_src = len(srcs)
        sum2r_dt = np.zeros(n_t, dtype=np.int64)
        sum2r_lr = np.zeros(n_t, dtype=np.int64)
        c_dt = 0
        c_lr = 0
        c_dt_tol = 0
        c_lr_tol = 0
        min_u_dt = n_t + 1
        min_u_lr = n_t + 1

        X_t = X_by_rel[t]
        for s in srcs:
            observed_edges.add((s, t))
            dt = tree_models[s]
            lr = lr_models[s]
            p_dt = dt.predict_proba(X_t)[:, list(dt.classes_).index(1)].astype(np.float64)
            p_lr = lr.predict_proba(X_t)[:, list(lr.classes_).index(1)].astype(np.float64)
            assert np.all(np.isfinite(p_dt)) and np.all(np.isfinite(p_lr)), (s, t)

            u_dt = int(len(np.unique(p_dt)))
            u_lr = int(len(np.unique(p_lr)))
            min_u_dt = min(min_u_dt, u_dt)
            min_u_lr = min(min_u_lr, u_lr)
            if u_dt <= 1:
                c_dt += 1
            if float(p_dt.max() - p_dt.min()) <= 1e-12:
                c_dt_tol += 1
            if u_lr <= 1:
                c_lr += 1
            if float(p_lr.max() - p_lr.min()) <= 1e-12:
                c_lr_tol += 1

            # Exact doubled midranks; cross-check against scipy rankdata
            r2_dt = doubled_midranks(p_dt)
            r2_lr = doubled_midranks(p_lr)
            assert np.all(np.abs(r2_dt.astype(np.float64) - 2.0 * rankdata(p_dt, method="average")) < 1e-12)
            assert np.all(np.abs(r2_lr.astype(np.float64) - 2.0 * rankdata(p_lr, method="average")) < 1e-12)
            sum2r_dt += r2_dt
            sum2r_lr += r2_lr

        tree_const_edges_total += c_dt
        lr_const_edges_total += c_lr
        tree_const_tol_total += c_dt_tol
        lr_const_tol_total += c_lr_tol

        denom = 2.0 * float(n_t) * float(k_src)
        mean_dt = sum2r_dt.astype(np.float64) / denom
        mean_lr = sum2r_lr.astype(np.float64) / denom

        npz_payload[f"{t}/tree_sum2r"] = sum2r_dt
        npz_payload[f"{t}/lr_sum2r"] = sum2r_lr
        npz_payload[f"{t}/tree_mean_rank"] = mean_dt
        npz_payload[f"{t}/lr_mean_rank"] = mean_lr
        npz_payload[f"{t}/sources"] = np.array(srcs, dtype="<U64")

        ss = src_stats[t]
        source_rows.append(
            {
                "target": t,
                "parent": tp,
                "target_family": tf,
                "n_modules": n_t,
                "n_sources": k_src,
                "same_family_edges": sf_cnt,
                "same_parent_edges": sp_cnt,
                "tree_const_edges": c_dt,
                "lr_const_edges": c_lr,
                "tree_const_tol1e12_edges": c_dt_tol,
                "lr_const_tol1e12_edges": c_lr_tol,
                "tree_min_unique_probs": int(min_u_dt),
                "lr_min_unique_probs": int(min_u_lr),
                "src_tree_n_leaves": ss["src_tree_n_leaves"],
                "src_tree_depth": ss["src_tree_depth"],
                "src_tree_const_train": ss["src_tree_const_train"],
                "src_lr_n_iter": ss["src_lr_n_iter"],
                "src_lr_const_train": ss["src_lr_const_train"],
                "sources_semicolon": ";".join(srcs),
            }
        )

    assert len(observed_edges) == 2916
    assert observed_edges == expected_edge_set
    assert same_family_total == 0 and same_parent_total == 0

    meta = {
        "protocol": "v43_posthoc_nonlinear_mechanism_stress_test",
        "inputs": ["TargetOnly_MeanRank (modules.npz)", "SingleMetric_Complexity (additional25.npz)"],
        "input_preprocessing": "within-release independent unlabeled average midrank divided by N (ties preserved)",
        "input_unsupervised_verification": {
            "target_only_meanrank_group_mismatches": tr_group_mism,
            "single_metric_complexity_group_mismatches": cc_group_mism,
            "n_releases_checked": len(targets),
            "n_modules_checked": tot_modules,
            "complexity_selection_basis": "static column-name matching (no label access); verified invariant across all identical cleaned-feature groups in feature_groups.npz",
        },
        "models": {
            "Nonlin_Tree_D4": {
                "class": "sklearn.tree.DecisionTreeClassifier",
                "params": {"max_depth": 4, "min_samples_leaf": 10, "random_state": 42, "criterion": "gini", "class_weight": None},
            },
            "Linear_LR_Ref": {
                "class": "sklearn.linear_model.LogisticRegression",
                "params": {"C": 1, "solver": "lbfgs", "max_iter": 1000, "random_state": 42, "class_weight": None},
            },
        },
        "aggregation": "each source release fitted once and reused; equal-weight target ensemble via exact int64 sum of doubled within-target midranks (constant predictions retained)",
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "graph_verification": {
            "n_targets": len(targets),
            "n_parents": len(set(pm.values())),
            "lucene_parent": LUCENE_PARENT,
            "lucene_members": sorted(LUCENE_MEMBERS),
            "n_valid_edges": len(observed_edges),
            "same_family_edges": same_family_total,
            "same_parent_edges": same_parent_total,
            "fit_warnings": len(fit_warnings),
        },
        "constant_edge_stats": {
            "tree_const_edges_strict": tree_const_edges_total,
            "lr_const_edges_strict": lr_const_edges_total,
            "tree_const_edges_tol1e12": tree_const_tol_total,
            "lr_const_edges_tol1e12": lr_const_tol_total,
            "src_tree_const_train": sum(v["src_tree_const_train"] for v in src_stats.values()),
            "src_lr_const_train": sum(v["src_lr_const_train"] for v in src_stats.values()),
            "src_tree_leaves_min": min(v["src_tree_n_leaves"] for v in src_stats.values()),
            "src_tree_leaves_max": max(v["src_tree_n_leaves"] for v in src_stats.values()),
            "src_lr_n_iter_max": max(v["src_lr_n_iter"] for v in src_stats.values()),
        },
        "input_sha256": {
            "modules.npz": sha256_file(p_mod),
            "additional25.npz": sha256_file(p_add),
            "feature_groups.npz": sha256_file(p_fg),
            "inputs/p04/p0_4_rerun_manifest_sha256.json": sha256_file(p_man),
            "ks_edges42.csv": sha256_file(p_ks),
        },
    }

    meta_json = json.dumps(meta, indent=2, sort_keys=True)
    npz_payload["__meta__"] = np.array(meta_json)

    np.savez_compressed(ev / "nonlin43_scores.npz", **npz_payload)
    pd.DataFrame(source_rows).to_csv(ev / "nonlin43_sources.csv", index=False)
    (ev / "nonlin43_meta.json").write_text(meta_json + "\n", encoding="utf8")

    print(
        f"Trained and froze v43 nonlinear stress test (sklearn {sklearn.__version__}, "
        f"Python {sys.version.split()[0]}): 75 releases, 39 parents, 2,916 valid edges "
        f"(0 same-family, 0 same-parent); constant edges: tree={tree_const_edges_total}/2916, "
        f"lr={lr_const_edges_total}/2916; feature-group invariance mismatches: 0."
    )


if __name__ == "__main__":
    main()
