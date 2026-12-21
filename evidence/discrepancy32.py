"""Post-hoc 4/450 discrepancy audit and 9-rule common-support sensitivity (v32).

Standalone, deterministic, read-only over bundled evidence files.
Does not replace primary 39-parent results, assume independence across rules,
speculate on discrepancy root causes, or claim to resolve historical errors.

Run from source/evidence/:
    python -X utf8 -B discrepancy32.py

Inputs (read-only):
  - panel25_releases.csv
  - panel25_summary.csv
  - decomposition.csv
  - eligibility.csv
  - additional25.npz
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json

Outputs:
  - discrepancy32_releases.csv
  - discrepancy32_summary.csv
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

THRESHOLD = 1e-10
NEAR_TIE_EPS = 1e-12
SEED = 42
REPS = 50000

ORIG_METHODS = [
    ("ManualDown_Size", "size", "Size", "original3"),
    ("TargetOnly_MeanRank", "target_rank", "Target rank", "original3"),
    ("HDP_Random_LR", "LR", "Random LR", "original3"),
]

PANEL6_METHODS = [
    ("SingleMetric_Complexity", "Complexity", "panel6"),
    ("CLAMI", "CLAMI", "panel6"),
    ("HDP_PCA", "PCA", "panel6"),
    ("HDP_CORAL", "CORAL", "panel6"),
    ("HDP_KS_Nam", "KS", "panel6"),
    ("HDP_Random_SignFlip_LR", "Sign flip", "panel6"),
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def parent_boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def main() -> None:
    ev = Path(__file__).resolve().parent

    p25_rel = read_csv(ev / "panel25_releases.csv")
    p25_sum = read_csv(ev / "panel25_summary.csv").set_index("method")
    decomp = read_csv(ev / "decomposition.csv")[["target", "parent", "model", "A", "B", "C"]]
    elig = read_csv(ev / "eligibility.csv")
    pairs = read_csv(ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv")
    pm = json.loads((ev / "inputs/p04/p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8"))[
        "corrected_parent_mapping"
    ]
    N = np.load(ev / "additional25.npz")

    # 1. Verify parent mapping consistency across all bundled tables
    assert len(pm) == 75 and len(set(pm.values())) == 39
    assert elig.set_index("target")["parent"].to_dict() == pm
    assert decomp.groupby("target")["parent"].first().to_dict() == pm
    assert p25_rel.groupby("target")["parent"].first().to_dict() == pm

    pair_groups = {
        f"{fam}/{prj}": g.reset_index(drop=True) for (fam, prj), g in pairs.groupby(["family", "project"], sort=True)
    }
    assert set(pair_groups.keys()) == set(pm.keys())
    pair_counts = {k: int(len(g)) for k, g in pair_groups.items()}
    assert sum(pair_counts.values()) == 15428

    # 2. Verify all 450 extended-panel cells against additional25.npz and frozen indices
    diag_rows: dict[tuple[str, str], dict[str, object]] = {}
    for r in p25_rel.itertuples(index=False):
        g = pair_groups[r.target]
        m = int(len(g))
        h = g["pos_row_idx"].to_numpy()
        z = g["neg_row_idx"].to_numpy()
        s = N[f"{r.target}/{r.method}"].ravel()
        diff = s[h] - s[z]
        abs_diff = np.abs(diff)
        n_exact_ties = int((diff == 0.0).sum())
        n_near_ties = int(((abs_diff > 0.0) & (abs_diff <= NEAR_TIE_EPS)).sum())
        nonzero = abs_diff[abs_diff > 0.0]
        min_nonzero = float(nonzero.min()) if len(nonzero) else np.nan
        c_recalc = (int((diff > 0.0).sum()) + 0.5 * n_exact_ties) / m
        assert abs(c_recalc - r.C) < 1e-15, (r.target, r.method, c_recalc, r.C)
        c_minus_arch = float(r.C - r.archive)
        abs_err = abs(c_minus_arch)
        assert abs(abs_err - r.error) < 1e-15, (r.target, r.method, abs_err, r.error)
        diag_rows[(r.target, r.method)] = {
            "archive_C": float(r.archive),
            "C_minus_archive": c_minus_arch,
            "abs_error": abs_err,
            "discrepancy_gt_1e10": int(abs_err > THRESHOLD),
            "net_win_diff_halfwin_equiv": c_minus_arch * m,
            "abs_net_win_diff_halfwin_equiv": abs_err * m,
            "n_exact_ties": n_exact_ties,
            "n_near_ties_1e12": n_near_ties,
            "min_nonzero_abs_diff": min_nonzero,
        }

    # 3. Uniquely identify the 4 discrepant cells and 4 releases via threshold 1e-10
    dis = p25_rel.loc[p25_rel["error"] > THRESHOLD].sort_values(["target", "method"]).reset_index(drop=True)
    ok_446 = p25_rel.loc[p25_rel["error"] <= THRESHOLD]
    assert len(dis) == 4 and len(ok_446) == 446
    assert float(ok_446["error"].max()) <= 1.1102230246251565e-16

    bad_targets = sorted(dis["target"].unique().tolist())
    bad_parents = sorted(dis["parent"].unique().tolist())
    assert bad_targets == ["PROMISE/camel-1.2", "PROMISE/prop-1", "PROMISE/prop-5", "PROMISE/redktor"]
    assert bad_parents == ["PROMISE/camel", "PROMISE/prop", "PROMISE/redktor"]

    # Check exact cell-level diagnostics (half-win-equivalent net win diff, NOT flipped-pair count)
    expected_cells = {
        ("PROMISE/camel-1.2", "CLAMI"): (198, +0.5, 4, 0),
        ("PROMISE/prop-1", "HDP_CORAL"): (2692, +0.5, 128, 0),
        ("PROMISE/prop-5", "HDP_CORAL"): (1287, -0.5, 123, 0),
        ("PROMISE/redktor", "HDP_PCA"): (24, -1.0, 0, 0),
    }
    for (tgt, meth), (exp_m, exp_net, exp_ties, exp_near) in expected_cells.items():
        d = diag_rows[(tgt, meth)]
        assert pair_counts[tgt] == exp_m
        assert math.isclose(float(d["net_win_diff_halfwin_equiv"]), exp_net, abs_tol=1e-9), (tgt, meth, d)
        assert int(d["n_exact_ties"]) == exp_ties
        assert int(d["n_near_ties_1e12"]) == exp_near

    # 4. Assemble unified 9-method per-release table (9 * 75 = 675 rows)
    rel_frames: list[pd.DataFrame] = []
    for m, ecol, label, grp in ORIG_METHODS:
        sub = (
            decomp.loc[decomp["model"] == m, ["target", "parent", "A", "B", "C"]]
            .merge(elig[["target", ecol]].rename(columns={ecol: "E"}), on="target", how="inner")
            .sort_values("target")
            .reset_index(drop=True)
        )
        assert len(sub) == 75
        sub["method"] = m
        sub["label"] = label
        sub["panel_group"] = grp
        sub["n_pairs"] = sub["target"].map(pair_counts)
        sub["A_minus_B"] = sub["A"] - sub["B"]
        sub["C_minus_B"] = sub["C"] - sub["B"]
        sub["archive_C"] = np.nan
        sub["C_minus_archive"] = np.nan
        sub["abs_error"] = np.nan
        sub["discrepancy_gt_1e10"] = 0
        sub["net_win_diff_halfwin_equiv"] = np.nan
        sub["abs_net_win_diff_halfwin_equiv"] = np.nan
        sub["n_exact_ties"] = np.nan
        sub["n_near_ties_1e12"] = np.nan
        sub["min_nonzero_abs_diff"] = np.nan
        rel_frames.append(sub)

    for m, label, grp in PANEL6_METHODS:
        sub = (
            p25_rel.loc[p25_rel["method"] == m, ["target", "parent", "A", "E", "B", "C"]]
            .sort_values("target")
            .reset_index(drop=True)
        )
        assert len(sub) == 75
        sub["method"] = m
        sub["label"] = label
        sub["panel_group"] = grp
        sub["n_pairs"] = sub["target"].map(pair_counts)
        sub["A_minus_B"] = sub["A"] - sub["B"]
        sub["C_minus_B"] = sub["C"] - sub["B"]
        diags = [diag_rows[(t, m)] for t in sub["target"]]
        for col in [
            "archive_C",
            "C_minus_archive",
            "abs_error",
            "discrepancy_gt_1e10",
            "net_win_diff_halfwin_equiv",
            "abs_net_win_diff_halfwin_equiv",
            "n_exact_ties",
            "n_near_ties_1e12",
            "min_nonzero_abs_diff",
        ]:
            sub[col] = [d[col] for d in diags]
        rel_frames.append(sub)

    all9 = pd.concat(rel_frames, ignore_index=True)
    all9["excluded_drop4_releases"] = all9["target"].isin(bad_targets).astype(int)
    all9["excluded_drop3_parents"] = all9["parent"].isin(bad_parents).astype(int)
    col_order = [
        "target",
        "parent",
        "method",
        "label",
        "panel_group",
        "n_pairs",
        "A",
        "E",
        "B",
        "C",
        "A_minus_B",
        "C_minus_B",
        "archive_C",
        "C_minus_archive",
        "abs_error",
        "discrepancy_gt_1e10",
        "net_win_diff_halfwin_equiv",
        "abs_net_win_diff_halfwin_equiv",
        "n_exact_ties",
        "n_near_ties_1e12",
        "min_nonzero_abs_diff",
        "excluded_drop4_releases",
        "excluded_drop3_parents",
    ]
    all9 = all9[col_order]
    for icol in ("n_exact_ties", "n_near_ties_1e12"):
        all9[icol] = pd.array(all9[icol], dtype="Int64")
    assert len(all9) == 675
    assert int(all9["discrepancy_gt_1e10"].sum()) == 4
    all9.to_csv(ev / "discrepancy32_releases.csv", index=False)

    # 5. Post-hoc common-support sensitivity across all 9 methods together
    method_meta = [(m, label, grp) for m, _, label, grp in ORIG_METHODS] + PANEL6_METHODS
    supports = [
        ("full_75r_39p", all9["target"].notna(), 75, 39, 15428),
        ("drop4_releases_71r_38p", all9["excluded_drop4_releases"] == 0, 71, 38, 11227),
        ("drop3_parents_64r_36p", all9["excluded_drop3_parents"] == 0, 64, 36, 6407),
    ]

    sum_rows: list[dict[str, object]] = []
    for sup_name, mask, exp_rel, exp_par, exp_pairs in supports:
        sub = all9.loc[mask]
        rem_targets = sorted(sub["target"].unique().tolist())
        rem_parents = sorted(sub["parent"].unique().tolist())
        rem_pairs = sum(pair_counts[t] for t in rem_targets)
        assert (len(rem_targets), len(rem_parents), rem_pairs) == (exp_rel, exp_par, exp_pairs)

        for m, label, grp in method_meta:
            tm = sub.loc[sub["method"] == m]
            assert len(tm) == exp_rel
            # Equal-release within parent, then equal-parent across remaining parents
            g = tm.groupby("parent", sort=True)[["A", "E", "B", "C"]].mean()
            assert len(g) == exp_par
            A_m, E_m, B_m, C_m = [float(g[c].mean()) for c in ("A", "E", "B", "C")]
            drop_ab = A_m - B_m
            ea = E_m - A_m
            be = B_m - E_m
            cb_vec = (g["C"] - g["B"]).to_numpy(dtype=np.float64)
            cb_m = float(cb_vec.mean())
            assert abs(cb_m - (C_m - B_m)) < 1e-15
            ci_lo, ci_hi = parent_boot_ci(cb_vec)
            crosses_zero = bool(ci_lo <= 0.0 <= ci_hi)

            # Verify exact reproduction of panel25_summary.csv on full support
            if sup_name == "full_75r_39p" and grp == "panel6":
                ref = p25_sum.loc[m]
                for k, v in [("A", A_m), ("E", E_m), ("B", B_m), ("C", C_m), ("delta", cb_m), ("lo", ci_lo), ("hi", ci_hi)]:
                    assert abs(v - float(ref[k])) < 1e-12, (m, k, v, ref[k])

            sum_rows.append(
                {
                    "support": sup_name,
                    "n_releases": exp_rel,
                    "n_parents": exp_par,
                    "n_pairs": exp_pairs,
                    "method": m,
                    "label": label,
                    "panel_group": grp,
                    "A": A_m,
                    "E": E_m,
                    "B": B_m,
                    "C": C_m,
                    "drop_A_to_B": drop_ab,
                    "drop_A_to_B_pp": 100.0 * drop_ab,
                    "E_minus_A_pp": 100.0 * ea,
                    "B_minus_E_pp": 100.0 * be,
                    "C_minus_B": cb_m,
                    "C_minus_B_pp": 100.0 * cb_m,
                    "C_minus_B_ci_lo": ci_lo,
                    "C_minus_B_ci_hi": ci_hi,
                    "C_minus_B_ci_lo_pp": 100.0 * ci_lo,
                    "C_minus_B_ci_hi_pp": 100.0 * ci_hi,
                    "ci_crosses_zero": crosses_zero,
                }
            )

    sum_df = pd.DataFrame(sum_rows)
    assert len(sum_df) == 27

    # 6. Verify invariance of qualitative conclusions and zero-crossing CI counts
    for sup_name in ("full_75r_39p", "drop4_releases_71r_38p", "drop3_parents_64r_36p"):
        s_sub = sum_df.loc[sum_df["support"] == sup_name]
        non_size = s_sub.loc[s_sub["method"] != "ManualDown_Size"]
        p6 = s_sub.loc[s_sub["panel_group"] == "panel6"]
        assert int(s_sub["ci_crosses_zero"].sum()) == 8
        assert int(non_size["ci_crosses_zero"].sum()) == 7
        assert int(p6["ci_crosses_zero"].sum()) == 5
        excl = s_sub.loc[~s_sub["ci_crosses_zero"], "method"].tolist()
        assert excl == ["HDP_PCA"]
        assert (s_sub["drop_A_to_B_pp"] > 20.0).all()
        assert (s_sub["B_minus_E_pp"] < s_sub["E_minus_A_pp"]).all()

    sum_df.to_csv(ev / "discrepancy32_summary.csv", index=False)

    print("Discrepant cells (>1e-10 across 450 extended-panel cells):")
    dis_view = all9.loc[all9["discrepancy_gt_1e10"] == 1, [
        "target", "parent", "method", "n_pairs", "C", "archive_C", "C_minus_archive",
        "net_win_diff_halfwin_equiv", "n_exact_ties", "n_near_ties_1e12",
    ]]
    print(dis_view.to_string(index=False))
    print("\nCommon-support sensitivity summary (9 rules x 3 supports):")
    for sup_name in ("full_75r_39p", "drop4_releases_71r_38p", "drop3_parents_64r_36p"):
        s_sub = sum_df.loc[sum_df["support"] == sup_name]
        r0 = s_sub.iloc[0]
        print(
            f"  {sup_name}: {int(r0['n_releases'])} releases, {int(r0['n_parents'])} parents, "
            f"{int(r0['n_pairs'])} pairs | A-B drop {s_sub['drop_A_to_B_pp'].min():.2f}--"
            f"{s_sub['drop_A_to_B_pp'].max():.2f} pp | non-size C-B crossing 0: "
            f"{int(s_sub.loc[s_sub['method']!='ManualDown_Size', 'ci_crosses_zero'].sum())}/8"
        )


if __name__ == "__main__":
    main()
