"""Post-hoc KS Nam fallback coverage sensitivity audit (v42).

POST-HOC PROTOCOL SPECIFICATION (recorded prior to production generation):
- Status: Post-hoc offline coverage sensitivity audit addressing Claude P0-1 /
  GPT M1 on the existing locally refitted KS Nam harness adaptation
  (`HDP_KS_Nam`) and the historical per-edge KS table (`ks_edges42.csv`,
  extracted from frozen `step1_all2all_directed_pairs.csv`, original SHA-256
  2C55E16C6A56033B0DDAC39AEEA148D0B7649CFCBE3FD6A487FECCDF87209A2A, after
  removing the 6 same-parent Lucene edges). Not pre-registered, non-causal,
  does NOT replace primary 39-parent results (Table X / Table XIV), and is NOT
  a native reproduction of Nam et al.'s KS HDP algorithm.
- Provenance and historical-mask qualification:
  * Per-edge fallback flags (`ks_fallback` in {0, 1}) originate from the
    historical per-edge archive (`ks_edges42.csv`), whereas per-source
    percentile ranks come from the bundled refit cache (`source_ranks38.npz`).
  * Per-target fallback totals in `ks_edges42.csv` match `panel25_counts.csv`
    (`new_fallback`) on all 75/75 targets (1,937 fallbacks, 979 non-fallbacks,
    2,916 valid cross-family, cross-parent edges; 0 mismatches).
  * Because `source_ranks38.npz` does not store per-edge fallback flags from
    the refit run, filtering the refit cache with the historical mask cannot
    by itself guarantee edge-for-edge identity of fallback triggers between the
    historical run and the refit cache.
- Edge-level alignment with historical per-edge table:
  * Recomputed single-source paired accuracies from `source_ranks38.npz` agree
    with `ks_edges42.csv` (`HDP_KS_Nam_auc_paired`) within <= 1.11e-16 on
    2,913 of 2,916 edges (including all 979/979 non-fallback edges).
  * Exactly 3 edges exceed 1e-10 (all flagged `ks_fallback == 1`; causes left
    unspeculated):
      1) NASA/CM1 -> PROMISE/prop-1 (m=2,692): refit - hist = +0.0001857355 (+0.5/2,692)
      2) NASA/PC1 -> PROMISE/prop-1 (m=2,692): refit - hist = -0.0001857355 (-0.5/2,692)
      3) AEEEM/LC -> PROMISE/prop-5 (m=1,287): refit - hist = +0.0003885004 (+0.5/1,287)
  * Every common-support comparison is reported both on all legal edges and
    after excluding those 3 discrepant edges (`all_no3`: 2,913 edges overall,
    2,850 on the 74 supported targets).
- Support, weighting, scoring, and floating-point tie policy:
  * Retaining only historically non-fallback edges (`ks_fallback == 0`, 979
    edges) drops NASA/PC5 (63/63 fallbacks; singleton parent NASA/PC5; 460
    pairs) without zero-filling or coding missing-output edges as failures or
    ties. Common support covers 74 targets, 38 target parents, and 14,968
    frozen pairs, with minimum 2 non-fallback sources per target (PROMISE/prop-4:
    2/25; median 9; max 55).
  * Two source-side evaluation regimes on equal-source-release weights per
    target, aggregated target-side as equal-release within target parent then
    equal across the 38 supported target parents (half-credit ties; unadjusted
    paired 38-parent cluster bootstrap 95% CIs, 50,000 replicates, seed 42):
      1) Rank-average first, then evaluate C (refit cache; primary tolerance
         |diff| <= 1e-12 verified 100% identical to exact scaled-integer
         arithmetic 2 * n_modules * rank and order-invariant across all targets;
         strict == 0.0 sensitivity recorded for forward and reversed orders).
      2) Evaluate each single source first, then average equally across
         eligible source releases per target (computed both from the refit
         cache and directly from the historical per-edge table `ks_edges42.csv`).
- Interpretive boundaries:
  * Filtering out 1,937 fallback edges alters retained source-project
    composition sharply (non-fallback share spans 8.6% for AEEEM sources to
    64.0% for SOFTLAB sources), so any shift between non-fallback and all-legal
    sources cannot be interpreted as a causal effect of the fallback mechanism.
  * Edges without valid non-fallback KS output cannot be treated as 0.0
    failures or 0.5 ties; non-significant intervals do not imply equivalence.

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B ks42.py

Inputs (read-only):
  - ks_edges42.csv
  - source_ranks38.npz
  - additional25.npz
  - panel25_counts.csv
  - source38_releases.csv
  - source38_summary.csv
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json
  - inputs/p04/legacy_28methods_39parents_2916edges.csv

Outputs:
  - ks42_edges.csv     (2,916 rows: per-edge alignment and fallback status)
  - ks42_releases.csv  (75 rows: per-target coverage, accuracies, and tie checks)
  - ks42_summary.csv   (summary means, contrasts, 50,000-rep seed-42 CIs, and sensitivity diagnostics)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
REPS = 50000
TIE_EPS = 1e-12
DISC_EPS = 1e-10
METHOD_KEY = "HDP_KS_Nam"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    means = np.random.default_rng(seed).choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def score_diff(diff: np.ndarray, eps: float = TIE_EPS) -> tuple[float, int]:
    if eps == 0.0:
        ties = int((diff == 0.0).sum())
        wins = int((diff > 0.0).sum())
    else:
        ties = int((np.abs(diff) <= eps).sum())
        wins = int((diff > eps).sum())
    return float((wins + 0.5 * ties) / len(diff)), ties


def verify_pure_python_subset(
    pos_mat: np.ndarray,
    neg_mat: np.ndarray,
    n_modules: int,
    expected_rankavg: float,
    expected_single: float,
) -> None:
    """Independent pure-Python exact-integer verification for a target's selected sources."""
    k_src, m_pairs = pos_mat.shape
    assert k_src > 0
    p_list = pos_mat.tolist()
    n_list = neg_mat.tolist()
    scale = 2 * n_modules

    ens_wins = 0.0
    for j in range(m_pairs):
        sp = 0.0
        sn = 0.0
        ip = 0
        in_ = 0
        for i in range(k_src):
            vp = p_list[i][j]
            vn = n_list[i][j]
            sp += vp
            sn += vn
            ip += round(vp * scale)
            in_ += round(vn * scale)
        d_f = (sp / k_src) - (sn / k_src)
        d_i = ip - in_
        assert (abs(d_f) <= TIE_EPS) == (d_i == 0), f"Exact vs tol mismatch pair {j}: {d_f}, {d_i}"
        if d_i > 0:
            assert d_f > TIE_EPS
            ens_wins += 1.0
        elif d_i == 0:
            ens_wins += 0.5
        else:
            assert d_f < -TIE_EPS
    assert abs((ens_wins / m_pairs) - expected_rankavg) < 1e-15

    s_total = 0.0
    for i in range(k_src):
        w_i = 0.0
        rp = p_list[i]
        rn = n_list[i]
        for j in range(m_pairs):
            d_ij = rp[j] - rn[j]
            if d_ij > 0.0:
                w_i += 1.0
            elif d_ij == 0.0:
                w_i += 0.5
        s_total += w_i / m_pairs
    assert abs((s_total / k_src) - expected_single) < 1e-15


def eval_subset(
    pos: np.ndarray,
    neg: np.ndarray,
    ip: np.ndarray,
    in_: np.ndarray,
    refit_accs: np.ndarray,
    hist_accs: np.ndarray,
    mask: np.ndarray,
    n_modules: int,
) -> dict[str, object]:
    idx = np.where(mask)[0]
    k = int(len(idx))
    m_pairs = int(pos.shape[1])
    if k == 0:
        return {
            "n": 0,
            "rankavg_tol": np.nan,
            "rankavg_eq0": np.nan,
            "rankavg_rev0": np.nan,
            "single_refit": np.nan,
            "single_hist": np.nan,
            "all_src_eq": 0,
            "theory0_non_alleq": 0,
            "near1e12_fwd": 0,
            "near1e12_rev": 0,
            "min_nz_rankavg": np.nan,
            "min_nz_single": np.nan,
        }

    pm_sub = pos[idx]
    nm_sub = neg[idx]
    ip_sub = ip[idx]
    in_sub = in_[idx]

    # Sequential forward accumulation (matching refit25 / source38 storage order)
    acc_p = np.zeros(m_pairs, dtype=np.float64)
    acc_n = np.zeros(m_pairs, dtype=np.float64)
    for i in range(k):
        acc_p += pm_sub[i]
        acc_n += nm_sub[i]
    d_fwd = (acc_p / k) - (acc_n / k)

    # Sequential reversed accumulation (floating-point order sensitivity)
    acc_pr = np.zeros(m_pairs, dtype=np.float64)
    acc_nr = np.zeros(m_pairs, dtype=np.float64)
    for i in range(k - 1, -1, -1):
        acc_pr += pm_sub[i]
        acc_nr += nm_sub[i]
    d_rev = (acc_pr / k) - (acc_nr / k)

    d_int = ip_sub.sum(axis=0) - in_sub.sum(axis=0)
    all_eq = np.all(ip_sub == in_sub, axis=0)
    assert np.array_equal(all_eq, np.all(pm_sub == nm_sub, axis=0))

    c_tol, _ = score_diff(d_fwd, TIE_EPS)
    c_eq0, _ = score_diff(d_fwd, 0.0)
    c_rev_tol, _ = score_diff(d_rev, TIE_EPS)
    c_rev0, _ = score_diff(d_rev, 0.0)
    c_int = float(((d_int > 0).sum() + 0.5 * (d_int == 0).sum()) / m_pairs)
    assert abs(c_tol - c_int) < 1e-15
    assert abs(c_rev_tol - c_int) < 1e-15

    near_fwd = int(((np.abs(d_fwd) > 0.0) & (np.abs(d_fwd) <= TIE_EPS)).sum())
    near_rev = int(((np.abs(d_rev) > 0.0) & (np.abs(d_rev) <= TIE_EPS)).sum())
    th0 = int(((~all_eq) & (d_int == 0)).sum())
    nz_ens = np.abs(d_fwd)[d_int != 0]
    min_nz_ens = float(nz_ens.min()) if len(nz_ens) else np.nan

    sd_sub = pm_sub - nm_sub
    assert int(((np.abs(sd_sub) > 0.0) & (np.abs(sd_sub) <= TIE_EPS)).sum()) == 0
    nz_sgl = np.abs(sd_sub)[ip_sub != in_sub]
    min_nz_sgl = float(nz_sgl.min()) if len(nz_sgl) else np.nan

    sgl_refit = float(refit_accs[idx].mean())
    sgl_hist = float(hist_accs[idx].mean())

    verify_pure_python_subset(pm_sub, nm_sub, n_modules, c_tol, sgl_refit)

    return {
        "n": k,
        "rankavg_tol": c_tol,
        "rankavg_eq0": c_eq0,
        "rankavg_rev0": c_rev0,
        "single_refit": sgl_refit,
        "single_hist": sgl_hist,
        "all_src_eq": int(all_eq.sum()),
        "theory0_non_alleq": th0,
        "near1e12_fwd": near_fwd,
        "near1e12_rev": near_rev,
        "min_nz_rankavg": min_nz_ens,
        "min_nz_single": min_nz_sgl,
    }


def main() -> None:
    ev = Path(__file__).resolve().parent

    pm: dict[str, str] = json.loads(
        (ev / "inputs/p04/p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8")
    )["corrected_parent_mapping"]
    assert len(pm) == 75 and len(set(pm.values())) == 39
    targets = sorted(pm.keys())

    pairs = read_csv(ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv")
    assert len(pairs) == 15428
    pair_counts = {
        f"{fam}/{prj}": int(len(g))
        for (fam, prj), g in pairs.groupby(["family", "project"], sort=True)
    }
    assert sorted(pair_counts.keys()) == targets

    ks_hist = read_csv(ev / "ks_edges42.csv")
    assert list(ks_hist.columns) == ["source", "target", "ks_fallback", "HDP_KS_Nam_auc_paired"]
    assert len(ks_hist) == 2916
    assert not ks_hist.isna().any().any()
    assert not ks_hist.duplicated(["source", "target"]).any()
    assert ks_hist["source"].isin(pm).all() and ks_hist["target"].isin(pm).all()
    assert (ks_hist["source"].str.split("/").str[0] != ks_hist["target"].str.split("/").str[0]).all()
    assert (ks_hist["source"].map(pm) != ks_hist["target"].map(pm)).all()
    assert ks_hist["ks_fallback"].isin([0, 1]).all()
    assert int(ks_hist["ks_fallback"].sum()) == 1937
    assert int((ks_hist["ks_fallback"] == 0).sum()) == 979

    fb_map = {(r.source, r.target): int(r.ks_fallback) for r in ks_hist.itertuples(index=False)}
    hist_acc_map = {
        (r.source, r.target): float(r.HDP_KS_Nam_auc_paired) for r in ks_hist.itertuples(index=False)
    }

    p25_cnt = read_csv(ev / "panel25_counts.csv")
    p25_cnt["target"] = p25_cnt["family"] + "/" + p25_cnt["project"]
    p25_ks = p25_cnt.loc[p25_cnt["model"] == METHOD_KEY].set_index("target")
    assert len(p25_ks) == 75

    s38_rel = read_csv(ev / "source38_releases.csv")
    s38_ks = s38_rel.loc[s38_rel["method"] == METHOD_KEY].set_index("target")
    assert len(s38_ks) == 75
    s38_sum = read_csv(ev / "source38_summary.csv").set_index("method")
    leg = read_csv(ev / "inputs/p04/legacy_28methods_39parents_2916edges.csv").set_index("method")

    add25 = np.load(ev / "additional25.npz")
    sr = np.load(ev / "source_ranks38.npz")
    methods = [str(m) for m in sr["__methods__"].tolist()]
    ks_idx = methods.index(METHOD_KEY)

    edge_rows: list[dict[str, object]] = []
    rel_rows: list[dict[str, object]] = []

    for t in targets:
        tgt_fam = t.split("/", 1)[0]
        m_pairs = pair_counts[t]
        n_modules = int(len(add25[f"{t}/y"].ravel()))
        scale = 2 * n_modules

        srcs = [str(s) for s in sr[f"{t}/sources"].tolist()]
        ranks = sr[f"{t}/ranks"][ks_idx]
        assert ranks.dtype == np.float64
        n_src = len(srcs)
        assert ranks.shape == (n_src, 2, m_pairs)
        assert n_src == int(p25_ks.loc[t, "new_n"])
        assert n_src == int(s38_ks.loc[t, "n_src"])

        expected_sources = {s for s in targets if s.split("/", 1)[0] != tgt_fam and pm[s] != pm[t]}
        assert set(srcs) == expected_sources

        pos = ranks[:, 0, :]
        neg = ranks[:, 1, :]
        assert np.isfinite(pos).all() and np.isfinite(neg).all()
        assert float(pos.min()) >= 0.0 and float(pos.max()) <= 1.0
        assert float(neg.min()) >= 0.0 and float(neg.max()) <= 1.0

        ip = np.round(pos * scale).astype(np.int64)
        in_ = np.round(neg * scale).astype(np.int64)
        assert float(np.max(np.abs(pos * scale - ip))) < 1e-10
        assert float(np.max(np.abs(neg * scale - in_))) < 1e-10

        fb_flags = np.array([fb_map[(s, t)] for s in srcs], dtype=np.int64)
        hist_accs = np.array([hist_acc_map[(s, t)] for s in srcs], dtype=np.float64)
        n_fb_hist = int(fb_flags.sum())
        n_fb_p25 = int(p25_ks.loc[t, "new_fallback"])
        assert n_fb_hist == n_fb_p25, f"Per-target fallback mismatch on {t}: {n_fb_hist} vs {n_fb_p25}"

        s_diff = pos - neg
        refit_accs = ((s_diff > 0.0).astype(np.float64) + 0.5 * (s_diff == 0.0).astype(np.float64)).mean(axis=1)
        signed_diffs = refit_accs - hist_accs
        abs_diffs = np.abs(signed_diffs)
        disc_mask = abs_diffs > DISC_EPS

        for si, s in enumerate(srcs):
            d_i = s_diff[si]
            nz_i = np.abs(d_i)[ip[si] != in_[si]]
            edge_rows.append(
                {
                    "source": s,
                    "source_family": s.split("/", 1)[0],
                    "source_parent": pm[s],
                    "target": t,
                    "target_family": tgt_fam,
                    "target_parent": pm[t],
                    "m_pairs": m_pairs,
                    "ks_fallback_hist": int(fb_flags[si]),
                    "hist_auc_paired": float(hist_accs[si]),
                    "refit_auc_paired": float(refit_accs[si]),
                    "refit_minus_hist": float(signed_diffs[si]),
                    "abs_diff_vs_hist": float(abs_diffs[si]),
                    "discrepant_gt_1e10": int(disc_mask[si]),
                    "n_ties_refit": int((d_i == 0.0).sum()),
                    "min_true_nonzero_single": float(nz_i.min()) if len(nz_i) else np.nan,
                }
            )

        all_mask = np.ones(n_src, dtype=bool)
        nonfb_mask = fb_flags == 0
        all_no3_mask = ~disc_mask
        assert not (nonfb_mask & disc_mask).any(), f"Unexpected discrepant non-fallback edge on {t}"

        r_all = eval_subset(pos, neg, ip, in_, refit_accs, hist_accs, all_mask, n_modules)
        r_nonfb = eval_subset(pos, neg, ip, in_, refit_accs, hist_accs, nonfb_mask, n_modules)
        r_no3 = eval_subset(pos, neg, ip, in_, refit_accs, hist_accs, all_no3_mask, n_modules)

        # Cross-check bit-for-bit parity against source38_releases.csv
        assert abs(float(r_all["rankavg_tol"]) - float(s38_ks.loc[t, "base_C"])) < 1e-15
        assert abs(float(r_all["single_refit"]) - float(s38_ks.loc[t, "ctrlB_C"])) < 1e-15

        sup = int(r_nonfb["n"] > 0)
        rel_rows.append(
            {
                "target": t,
                "parent": pm[t],
                "target_family": tgt_fam,
                "n_modules": n_modules,
                "m_pairs": m_pairs,
                "n_all_edges": int(r_all["n"]),
                "n_fb_hist": n_fb_hist,
                "n_fb_panel25": n_fb_p25,
                "n_nonfb_hist": int(r_nonfb["n"]),
                "n_discrepant_edges": int(disc_mask.sum()),
                "n_all_no3_edges": int(r_no3["n"]),
                "supported_nonfb": sup,
                "all_rankavg_C": float(r_all["rankavg_tol"]),
                "all_rankavg_eq0_C": float(r_all["rankavg_eq0"]),
                "all_rankavg_rev0_C": float(r_all["rankavg_rev0"]),
                "all_single_refit_C": float(r_all["single_refit"]),
                "all_single_hist_C": float(r_all["single_hist"]),
                "nonfb_rankavg_C": float(r_nonfb["rankavg_tol"]),
                "nonfb_rankavg_eq0_C": float(r_nonfb["rankavg_eq0"]),
                "nonfb_rankavg_rev0_C": float(r_nonfb["rankavg_rev0"]),
                "nonfb_single_refit_C": float(r_nonfb["single_refit"]),
                "nonfb_single_hist_C": float(r_nonfb["single_hist"]),
                "all_no3_rankavg_C": float(r_no3["rankavg_tol"]),
                "all_no3_rankavg_eq0_C": float(r_no3["rankavg_eq0"]),
                "all_no3_rankavg_rev0_C": float(r_no3["rankavg_rev0"]),
                "all_no3_single_refit_C": float(r_no3["single_refit"]),
                "all_no3_single_hist_C": float(r_no3["single_hist"]),
                "diff_rankavg_nonfb_minus_all": float(r_nonfb["rankavg_tol"]) - float(r_all["rankavg_tol"]) if sup else np.nan,
                "diff_single_refit_nonfb_minus_all": float(r_nonfb["single_refit"]) - float(r_all["single_refit"]) if sup else np.nan,
                "diff_single_hist_nonfb_minus_all": float(r_nonfb["single_hist"]) - float(r_all["single_hist"]) if sup else np.nan,
                "diff_rankavg_nonfb_minus_all_no3": float(r_nonfb["rankavg_tol"]) - float(r_no3["rankavg_tol"]) if sup else np.nan,
                "diff_single_refit_nonfb_minus_all_no3": float(r_nonfb["single_refit"]) - float(r_no3["single_refit"]) if sup else np.nan,
                "diff_single_hist_nonfb_minus_all_no3": float(r_nonfb["single_hist"]) - float(r_no3["single_hist"]) if sup else np.nan,
                "all_theory0_non_alleq": int(r_all["theory0_non_alleq"]),
                "all_near_ties_1e12": int(r_all["near1e12_fwd"]),
                "nonfb_all_src_eq": int(r_nonfb["all_src_eq"]),
                "nonfb_theory0_non_alleq": int(r_nonfb["theory0_non_alleq"]),
                "nonfb_near_ties_1e12": int(r_nonfb["near1e12_fwd"]),
                "nonfb_rev_near_ties_1e12": int(r_nonfb["near1e12_rev"]),
                "all_no3_theory0_non_alleq": int(r_no3["theory0_non_alleq"]),
                "all_no3_near_ties_1e12": int(r_no3["near1e12_fwd"]),
                "min_nz_all_rankavg": float(r_all["min_nz_rankavg"]),
                "min_nz_nonfb_rankavg": float(r_nonfb["min_nz_rankavg"]),
                "min_nz_all_no3_rankavg": float(r_no3["min_nz_rankavg"]),
                "min_nz_single": float(r_all["min_nz_single"]),
            }
        )

    edge_df = pd.DataFrame(edge_rows)
    rel_df = pd.DataFrame(rel_rows)
    assert len(edge_df) == 2916
    assert len(rel_df) == 75
    assert int(edge_df["discrepant_gt_1e10"].sum()) == 3
    assert int(edge_df.loc[edge_df["ks_fallback_hist"] == 0, "discrepant_gt_1e10"].sum()) == 0
    assert float(edge_df.loc[edge_df["discrepant_gt_1e10"] == 0, "abs_diff_vs_hist"].max()) <= 1e-15

    missing_targets = rel_df.loc[rel_df["supported_nonfb"] == 0, "target"].tolist()
    assert missing_targets == ["NASA/PC5"]
    sup74 = rel_df.loc[rel_df["supported_nonfb"] == 1].copy()
    assert len(sup74) == 74
    assert int(sup74["parent"].nunique()) == 38
    assert int(sup74["m_pairs"].sum()) == 14968
    assert int(sup74["n_nonfb_hist"].min()) == 2

    # Save per-edge and per-target ledgers
    edge_df.to_csv(ev / "ks42_edges.csv", index=False)
    rel_df.to_csv(ev / "ks42_releases.csv", index=False)

    # Hierarchical target-side aggregation: equal-release within parent, then equal across parents
    par38 = sup74.groupby("parent", sort=True).mean(numeric_only=True)
    par39 = rel_df.groupby("parent", sort=True).mean(numeric_only=True)
    assert len(par38) == 38 and len(par39) == 39

    # Verify primary 39-parent KS values are untouched
    hist_leg_ks = float(leg.loc[METHOD_KEY, "mean_39"])
    assert abs(float(par39["all_rankavg_C"].mean()) - hist_leg_ks) < 1e-12
    assert abs(float(par39["all_rankavg_C"].mean()) - float(s38_sum.loc[METHOD_KEY, "base_39"])) < 1e-15
    assert abs(float(par39["all_single_refit_C"].mean()) - float(s38_sum.loc[METHOD_KEY, "ctrlB_39"])) < 1e-15

    sum_rows: list[dict[str, object]] = []

    def add_row(
        scope: str,
        regime: str,
        row_type: str,
        key: str,
        par_df: pd.DataFrame,
        col: str | None,
        vec: np.ndarray,
        n_targets: int,
        n_parents: int,
        n_pairs: int,
        n_edges: int,
        min_src: int,
        missing_tgt: str,
        eq0_shift_pp: float = np.nan,
        rev0_shift_pp: float = np.nan,
        theory0: int | float = np.nan,
        near1e12: int | float = np.nan,
        min_nz: float = np.nan,
    ) -> None:
        m_val = float(vec.mean())
        lo, hi = boot_ci(vec)
        sum_rows.append(
            {
                "scope": scope,
                "regime": regime,
                "row_type": row_type,
                "key": key,
                "n_targets": n_targets,
                "n_parents": n_parents,
                "n_pairs": n_pairs,
                "n_edges": n_edges,
                "min_sources_per_target": min_src,
                "missing_targets": missing_tgt,
                "mean": m_val,
                "ci_lo": lo,
                "ci_hi": hi,
                "mean_pp_if_contrast": 100.0 * m_val if row_type == "contrast" else np.nan,
                "ci_lo_pp_if_contrast": 100.0 * lo if row_type == "contrast" else np.nan,
                "ci_hi_pp_if_contrast": 100.0 * hi if row_type == "contrast" else np.nan,
                "eq0_minus_tol_pp": eq0_shift_pp,
                "rev0_minus_tol_pp": rev0_shift_pp,
                "theory0_non_alleq": theory0,
                "near_ties_1e12": near1e12,
                "min_true_nonzero": min_nz,
            }
        )

    # Common support: 74 targets, 38 parents, 14,968 pairs
    n_edges_all_74 = int(sup74["n_all_edges"].sum())
    n_edges_nonfb_74 = int(sup74["n_nonfb_hist"].sum())
    n_edges_no3_74 = int(sup74["n_all_no3_edges"].sum())
    min_src_all_74 = int(sup74["n_all_edges"].min())
    min_src_nonfb_74 = int(sup74["n_nonfb_hist"].min())
    min_src_no3_74 = int(sup74["n_all_no3_edges"].min())
    assert (n_edges_all_74, n_edges_nonfb_74, n_edges_no3_74) == (2853, 979, 2850)

    # 1) Rank-average first, then evaluate C (refit cache) on 74t/38p
    for key, col, eq0_col, rev0_col, ne, ms, th_col, nr_col, nz_col in [
        ("all_legal", "all_rankavg_C", "all_rankavg_eq0_C", "all_rankavg_rev0_C", n_edges_all_74, min_src_all_74, "all_theory0_non_alleq", "all_near_ties_1e12", "min_nz_all_rankavg"),
        ("nonfb_only", "nonfb_rankavg_C", "nonfb_rankavg_eq0_C", "nonfb_rankavg_rev0_C", n_edges_nonfb_74, min_src_nonfb_74, "nonfb_theory0_non_alleq", "nonfb_near_ties_1e12", "min_nz_nonfb_rankavg"),
        ("all_no3", "all_no3_rankavg_C", "all_no3_rankavg_eq0_C", "all_no3_rankavg_rev0_C", n_edges_no3_74, min_src_no3_74, "all_no3_theory0_non_alleq", "all_no3_near_ties_1e12", "min_nz_all_no3_rankavg"),
    ]:
        vec = par38[col].to_numpy(dtype=np.float64)
        add_row(
            "common_support_38p", "rankavg_refit", "level", key, par38, col, vec,
            74, 38, 14968, ne, ms, "NASA/PC5",
            eq0_shift_pp=100.0 * float(par38[eq0_col].mean() - par38[col].mean()),
            rev0_shift_pp=100.0 * float(par38[rev0_col].mean() - par38[col].mean()),
            theory0=int(sup74[th_col].sum()),
            near1e12=int(sup74[nr_col].sum()),
            min_nz=float(sup74[nz_col].min()),
        )
    add_row(
        "common_support_38p", "rankavg_refit", "contrast", "nonfb_minus_all", par38, None,
        (par38["nonfb_rankavg_C"] - par38["all_rankavg_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )
    add_row(
        "common_support_38p", "rankavg_refit", "contrast", "nonfb_minus_all_no3", par38, None,
        (par38["nonfb_rankavg_C"] - par38["all_no3_rankavg_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )

    # 2) Single-source score first, then equal-source-release mean (refit cache) on 74t/38p
    for key, col, ne, ms in [
        ("all_legal", "all_single_refit_C", n_edges_all_74, min_src_all_74),
        ("nonfb_only", "nonfb_single_refit_C", n_edges_nonfb_74, min_src_nonfb_74),
        ("all_no3", "all_no3_single_refit_C", n_edges_no3_74, min_src_no3_74),
    ]:
        vec = par38[col].to_numpy(dtype=np.float64)
        add_row(
            "common_support_38p", "single_src_refit", "level", key, par38, col, vec,
            74, 38, 14968, ne, ms, "NASA/PC5",
            eq0_shift_pp=0.0, rev0_shift_pp=0.0, theory0=0, near1e12=0,
            min_nz=float(sup74["min_nz_single"].min()),
        )
    add_row(
        "common_support_38p", "single_src_refit", "contrast", "nonfb_minus_all", par38, None,
        (par38["nonfb_single_refit_C"] - par38["all_single_refit_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )
    add_row(
        "common_support_38p", "single_src_refit", "contrast", "nonfb_minus_all_no3", par38, None,
        (par38["nonfb_single_refit_C"] - par38["all_no3_single_refit_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )

    # 3) Historical per-edge single-source table (ks_edges42.csv) on 74t/38p
    for key, col, ne, ms in [
        ("all_legal", "all_single_hist_C", n_edges_all_74, min_src_all_74),
        ("nonfb_only", "nonfb_single_hist_C", n_edges_nonfb_74, min_src_nonfb_74),
        ("all_no3", "all_no3_single_hist_C", n_edges_no3_74, min_src_no3_74),
    ]:
        vec = par38[col].to_numpy(dtype=np.float64)
        add_row(
            "common_support_38p", "single_src_hist", "level", key, par38, col, vec,
            74, 38, 14968, ne, ms, "NASA/PC5",
        )
    add_row(
        "common_support_38p", "single_src_hist", "contrast", "nonfb_minus_all", par38, None,
        (par38["nonfb_single_hist_C"] - par38["all_single_hist_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )
    add_row(
        "common_support_38p", "single_src_hist", "contrast", "nonfb_minus_all_no3", par38, None,
        (par38["nonfb_single_hist_C"] - par38["all_no3_single_hist_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )

    # 4) Cross-regime contrast on 74t/38p (Single-source minus Rank-average)
    add_row(
        "common_support_38p", "cross_regime_refit", "contrast", "nonfb_single_minus_rankavg", par38, None,
        (par38["nonfb_single_refit_C"] - par38["nonfb_rankavg_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_nonfb_74, min_src_nonfb_74, "NASA/PC5",
    )
    add_row(
        "common_support_38p", "cross_regime_refit", "contrast", "all_single_minus_rankavg", par38, None,
        (par38["all_single_refit_C"] - par38["all_rankavg_C"]).to_numpy(dtype=np.float64),
        74, 38, 14968, n_edges_all_74, min_src_all_74, "NASA/PC5",
    )

    # 5) Primary 39-parent reference (75 targets, 15,428 pairs; never replaced)
    for regime, key, col, ne, ms in [
        ("rankavg_refit", "all_legal", "all_rankavg_C", 2916, int(rel_df["n_all_edges"].min())),
        ("rankavg_refit", "all_no3", "all_no3_rankavg_C", 2913, int(rel_df["n_all_no3_edges"].min())),
        ("single_src_refit", "all_legal", "all_single_refit_C", 2916, int(rel_df["n_all_edges"].min())),
        ("single_src_refit", "all_no3", "all_no3_single_refit_C", 2913, int(rel_df["n_all_no3_edges"].min())),
        ("single_src_hist", "all_legal", "all_single_hist_C", 2916, int(rel_df["n_all_edges"].min())),
        ("single_src_hist", "all_no3", "all_no3_single_hist_C", 2913, int(rel_df["n_all_no3_edges"].min())),
    ]:
        vec = par39[col].to_numpy(dtype=np.float64)
        add_row(
            "primary_39p_reference", regime, "level", key, par39, col, vec,
            75, 39, 15428, ne, ms, "none",
        )

    sum_df = pd.DataFrame(sum_rows)
    assert len(sum_df) == 23
    sum_df.to_csv(ev / "ks42_summary.csv", index=False)

    disc_edges = edge_df.loc[edge_df["discrepant_gt_1e10"] == 1]
    print(
        f"Verified KS Nam fallback coverage audit: 2,916 valid edges (1,937 fallback, 979 non-fallback); "
        f"per-target fallbacks match panel25_counts.csv on 75/75 targets; "
        f"{len(disc_edges)} discrepant edges >1e-10 (all ks_fallback=1)."
    )
    for r in disc_edges.itertuples(index=False):
        print(
            f"  Discrepant edge: {r.source} -> {r.target} (fb={r.ks_fallback_hist}, m={r.m_pairs}) | "
            f"hist={r.hist_auc_paired:.6f}, refit={r.refit_auc_paired:.6f}, diff={r.refit_minus_hist:+.6e}"
        )
    cs = sum_df.loc[sum_df["scope"] == "common_support_38p"].set_index(["regime", "key"])
    for reg in ("rankavg_refit", "single_src_refit", "single_src_hist"):
        a = cs.loc[(reg, "all_legal")]
        n = cs.loc[(reg, "nonfb_only")]
        d_all = cs.loc[(reg, "nonfb_minus_all")]
        d_no3 = cs.loc[(reg, "nonfb_minus_all_no3")]
        print(
            f"  38p {reg:16s} | all={a['mean']:.4f}[{a['ci_lo']:.4f},{a['ci_hi']:.4f}] | "
            f"nonfb={n['mean']:.4f}[{n['ci_lo']:.4f},{n['ci_hi']:.4f}] | "
            f"diff={d_all['mean_pp_if_contrast']:+.2f}[{d_all['ci_lo_pp_if_contrast']:+.2f},{d_all['ci_hi_pp_if_contrast']:+.2f}] pp "
            f"(no3: {d_no3['mean_pp_if_contrast']:+.2f}[{d_no3['ci_lo_pp_if_contrast']:+.2f},{d_no3['ci_hi_pp_if_contrast']:+.2f}] pp)"
        )


if __name__ == "__main__":
    main()
