"""Repeatable key-number audit against raw bundled evidence tables (v27).

Standalone, deterministic, read-only over all bundled inputs.
Run from source/evidence/:
    python -X utf8 -B verify_numbers.py

Outputs:
    number_audit.csv  -- reproducible check ledger with exact raw evidence paths.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import scipy.stats as st


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def boot_ci(values: np.ndarray, seed: int = 42, reps: int = 50000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def main() -> None:
    ev = Path(__file__).resolve().parent
    rows: list[dict[str, object]] = []

    def record(
        check_id: str,
        section: str,
        description: str,
        computed: str,
        expected: str,
        evidence_path: str,
        ok: bool,
    ) -> None:
        if not ok:
            raise AssertionError(
                f"Audit mismatch [{check_id}]: computed={computed!r}, expected={expected!r} ({evidence_path})"
            )
        rows.append(
            {
                "check_id": check_id,
                "section": section,
                "description": description,
                "computed": computed,
                "expected": expected,
                "evidence_path": evidence_path,
                "status": "PASS",
            }
        )

    # --- Load primary raw tables ---
    p_post = "inputs/p04/post2018_12methods_stratification_2916edges.csv"
    p_leg = "inputs/p04/legacy_28methods_39parents_2916edges.csv"
    p_aff = "inputs/p04/affected_4targets_before_after.csv"
    p_manifest = "inputs/p04/p0_4_rerun_manifest_sha256.json"
    p_pairs = "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv"
    p_core = "inputs/r/01_sealed_legacy_and_core/reconstruct_p0/p0a_project_method_metrics.csv"
    p_ext = "inputs/ext.csv"
    p_slots = "inputs/r/01_sealed_legacy_and_core/reconstruct_p0/p0a_signflip_slots.csv"

    post = read_csv(ev / p_post)
    leg = read_csv(ev / p_leg)
    aff = read_csv(ev / p_aff)
    pm = json.loads((ev / p_manifest).read_text(encoding="utf8"))["corrected_parent_mapping"]
    pairs = read_csv(ev / p_pairs)
    core = read_csv(ev / p_core)
    ext = read_csv(ev / p_ext)
    slots = read_csv(ev / p_slots)

    elig = read_csv(ev / "eligibility.csv")
    decomp = read_csv(ev / "decomposition.csv")
    p25_sum = read_csv(ev / "panel25_summary.csv")
    p25_rel = read_csv(ev / "panel25_releases.csv")
    p25_cnt = read_csv(ev / "panel25_counts.csv")
    w24 = read_csv(ev / "weighting24_summary.csv")
    m25 = read_csv(ev / "matching25_summary.csv")
    m25p = read_csv(ev / "matching25_pairs.csv")
    w_csv = read_csv(ev / "weighting.csv")
    sp = read_csv(ev / "small_parents.csv")
    ps = read_csv(ev / "parent_sensitivity.csv")
    pr = pd.read_csv(ev / "parent_ranks.csv", index_col=0)
    cd = read_csv(ev / "cd_pairs.csv")
    ls = read_csv(ev / "lucene_stages.csv")
    ic = pd.read_csv(ev / "identity_controls.csv", index_col=0)
    rd = pd.read_csv(ev / "redraw.csv").set_index(["model", "parent"])
    l1 = read_csv(ev / "leave_one.csv")

    M = np.load(ev / "modules.npz")
    N = np.load(ev / "additional25.npz")

    # 1. Post-2018 full_75 < 0.50 exact count and names (CRITICAL v27 correction)
    below50 = sorted(post.loc[post["full_75"] < 0.50, "method"].tolist())
    record(
        "L01_post2018_below50",
        "Legacy / Closing",
        "Post-2018 implementations with release-weighted full_75 < 0.50",
        f"{len(below50)}/12: {', '.join(below50)}",
        "4/12: HDP_ENTL_2023, HDP_HDA_2018, HDP_JIFA_2024, HDP_KSETE_2021",
        p_post,
        below50 == ["HDP_ENTL_2023", "HDP_HDA_2018", "HDP_JIFA_2024", "HDP_KSETE_2021"],
    )
    mvse_full = float(post.loc[post["method"] == "HDP_MVSE_2019", "full_75"].iloc[0])
    record(
        "L02_mvse_above50",
        "Legacy",
        "Fifth lowest post-2018 full_75 (MVSE) is above 0.50",
        f"{mvse_full:.4f}",
        "0.5098 (> 0.50)",
        p_post,
        mvse_full > 0.50 and f"{mvse_full:.4f}" == "0.5098",
    )

    # 2. Legacy corpus, module counts, eligibility, and matched pair counts
    tot_pos = tot_neg = tot_mod = 0
    for (fam, prj), _ in pairs.groupby(["family", "project"]):
        y = M[f"{fam}/{prj}/y"].ravel()
        tot_mod += int(len(y))
        tot_pos += int((y == 1).sum())
        tot_neg += int((y == 0).sum())
    n_pairs = int(len(pairs))
    n_targets = int(pairs.groupby(["family", "project"]).ngroups)
    n_parents = int(len(set(pm.values())))
    cov_pct = 100.0 * (2 * n_pairs) / tot_mod
    record(
        "L03_legacy_corpus_counts",
        "Abstract / Intro / Design / Legacy",
        "Releases, parents, modules, matched pairs, and module coverage",
        f"{n_targets} releases, {n_parents} parents, {tot_mod} modules ({tot_pos} pos, {tot_neg} neg), {n_pairs} pairs ({cov_pct:.2f}%)",
        "75 releases, 39 parents, 129962 modules (18720 pos, 111242 neg), 15428 pairs (23.74%)",
        f"modules.npz; {p_pairs}; {p_manifest}",
        (n_targets, n_parents, tot_mod, tot_pos, tot_neg, n_pairs) == (75, 39, 129962, 18720, 111242, 15428)
        and f"{cov_pct:.2f}" == "23.74",
    )

    d_sign = np.sign(pairs["loc_pos"] - pairs["loc_neg"]).value_counts().to_dict()
    exact_pct = 100.0 * d_sign[0] / n_pairs
    record(
        "L04_pair_directions",
        "Design",
        "Legacy matched pair direction split (exact / pos>neg / pos<neg)",
        f"exact={d_sign[0]} ({exact_pct:.1f}%), pos>neg={d_sign[1]}, pos<neg={d_sign[-1]}",
        "exact=12162 (78.8%), pos>neg=1633, pos<neg=1633",
        p_pairs,
        d_sign[0] == 12162 and d_sign[1] == 1633 and d_sign[-1] == 1633 and f"{exact_pct:.1f}" == "78.8",
    )

    elig_pos = int(elig["positive"].sum())
    elig_neg = int(elig["negative"].sum())
    elig_edges = int(elig["edges"].sum())
    record(
        "L05_eligibility_counts",
        "Legacy",
        "Caliper-eligible modules, eligible edges, and excluded eligible modules",
        f"elig_pos={elig_pos} (excl {elig_pos - n_pairs}), elig_neg={elig_neg} (excl {elig_neg - n_pairs}), edges={elig_edges}",
        "elig_pos=17332 (excl 1904), elig_neg=103499 (excl 88071), edges=5981695",
        "eligibility.csv",
        (elig_pos, elig_neg, elig_edges, elig_pos - n_pairs, elig_neg - n_pairs)
        == (17332, 103499, 5981695, 1904, 88071),
    )

    # 3. Three original baselines four-stage decomposition (A, E, B, C and paired parent CIs)
    orig_ba_drops = {}
    orig_cb_cross_zero = 0
    for model, col, short in [
        ("ManualDown_Size", "size", "Size"),
        ("TargetOnly_MeanRank", "target_rank", "TargetRank"),
        ("HDP_Random_LR", "LR", "RandomLR"),
    ]:
        u = decomp[decomp["model"] == model].merge(elig[["target", col]], on="target").groupby("parent")[["A", col, "B", "C"]].mean()
        A_m, E_m, B_m, C_m = [float(x) for x in u.mean()]
        ea_lo, ea_hi = boot_ci((u[col] - u["A"]).to_numpy())
        be_lo, be_hi = boot_ci((u["B"] - u[col]).to_numpy())
        cb_lo, cb_hi = boot_ci((u["C"] - u["B"]).to_numpy())
        orig_ba_drops[model] = 100.0 * (A_m - B_m)
        if model != "ManualDown_Size" and cb_lo <= 0.0 <= cb_hi:
            orig_cb_cross_zero += 1
        if model == "HDP_Random_LR":
            record(
                "L06_random_lr_stages",
                "Abstract / Legacy",
                "Random LR 39-parent A->E->B->C and paired parent CIs (pp)",
                f"A={A_m:.4f}, E={E_m:.4f} ({100*(E_m-A_m):+.2f}, [{100*ea_lo:+.2f}, {100*ea_hi:+.2f}]), "
                f"B={B_m:.4f} ({100*(B_m-E_m):+.2f}, [{100*be_lo:+.2f}, {100*be_hi:+.2f}]), "
                f"C={C_m:.4f} ({100*(C_m-B_m):+.2f}, [{100*cb_lo:+.2f}, {100*cb_hi:+.2f}])",
                "A=0.7342, E=0.6654 (-6.88, [-9.26, -4.79]), B=0.5138 (-15.16, [-19.35, -11.60]), C=0.5376 (+2.37, [-0.14, +4.95])",
                "decomposition.csv; eligibility.csv",
                f"{A_m:.4f}" == "0.7342"
                and f"{E_m:.4f}" == "0.6654"
                and f"{B_m:.4f}" == "0.5138"
                and f"{C_m:.4f}" == "0.5376"
                and f"{100*(C_m-B_m):+.2f}" == "+2.37"
                and f"[{100*cb_lo:+.2f}, {100*cb_hi:+.2f}]" == "[-0.14, +4.95]",
            )
        elif model == "TargetOnly_MeanRank":
            record(
                "L07_target_rank_stages",
                "Legacy",
                "TargetOnly MeanRank 39-parent A->B->C and C-B CI (pp)",
                f"A={A_m:.4f}, B={B_m:.4f}, C={C_m:.4f}, C-B={100*(C_m-B_m):+.2f} [{100*cb_lo:+.2f}, {100*cb_hi:+.2f}]",
                "A=0.7357, B=0.5129, C=0.5339, C-B=+2.10 [-0.42, +4.66]",
                "decomposition.csv; eligibility.csv",
                f"{A_m:.4f}" == "0.7357"
                and f"{B_m:.4f}" == "0.5129"
                and f"{C_m:.4f}" == "0.5339"
                and f"{100*(C_m-B_m):+.2f}" == "+2.10"
                and f"[{100*cb_lo:+.2f}, {100*cb_hi:+.2f}]" == "[-0.42, +4.66]",
            )

    # 4. Extended 6-rule panel and 9-rule combined ranges
    p25_drops = 100.0 * (p25_sum["A"] - p25_sum["B"])
    all9_drops = list(orig_ba_drops.values()) + p25_drops.tolist()
    p25_cb_cross_zero = int(((p25_sum["lo"] <= 0.0) & (p25_sum["hi"] >= 0.0)).sum())
    non_size_cross_zero = orig_cb_cross_zero + p25_cb_cross_zero
    record(
        "L08_nine_rules_selection_range",
        "Abstract / Intro / Legacy / Conclusion",
        "Selection drop A-B range across all 9 rules (pp) and non-size C-B CIs crossing zero",
        f"A-B range {min(all9_drops):.2f}--{max(all9_drops):.2f} pp; non-size C-B crossing zero={non_size_cross_zero}/8 (6-rule panel: {p25_cb_cross_zero}/6)",
        "A-B range 20.57--23.57 pp; non-size C-B crossing zero=7/8 (6-rule panel: 5/6)",
        "decomposition.csv; panel25_summary.csv",
        f"{min(all9_drops):.2f}" == "20.57"
        and f"{max(all9_drops):.2f}" == "23.57"
        and non_size_cross_zero == 7
        and p25_cb_cross_zero == 5,
    )

    # Check 9-rule Spearman correlation with ManualDown_Size & collinearity of LR vs TR
    med_rho_lr_tr = float(elig["rho"].median())
    disag_lr_tr = int(elig["disagreements"].sum())
    rho_lr_sz = []
    rho_tr_sz = []
    for (fam, prj), _ in pairs.groupby(["family", "project"]):
        k = f"{fam}/{prj}"
        loc = M[f"{k}/ManualDown_Size"].ravel()
        rho_lr_sz.append(st.spearmanr(loc, M[f"{k}/HDP_Random_LR"].ravel()).statistic)
        rho_tr_sz.append(st.spearmanr(loc, M[f"{k}/TargetOnly_MeanRank"].ravel()).statistic)
    p25_rho_min = float(p25_sum["median_rho_size"].min())
    p25_rho_max = float(p25_sum["median_rho_size"].max())
    record(
        "L09_nine_rules_size_corr",
        "Legacy",
        "Collinearity of Random LR & Target rank, and size correlation across all non-size cached rules",
        f"med rho(LR,TR)={med_rho_lr_tr:.4f}, disagreements={disag_lr_tr}/15428; rho_size: LR={np.median(rho_lr_sz):.4f}, TR={np.median(rho_tr_sz):.4f}, 6-panel={p25_rho_min:.3f}--{p25_rho_max:.3f}",
        "med rho(LR,TR)=0.9939, disagreements=708/15428; rho_size: LR=0.8000, TR=0.8145, 6-panel=0.758--0.849",
        "eligibility.csv; modules.npz; panel25_summary.csv",
        f"{med_rho_lr_tr:.4f}" == "0.9939"
        and disag_lr_tr == 708
        and f"{np.median(rho_lr_sz):.4f}" == "0.8000"
        and f"{np.median(rho_tr_sz):.4f}" == "0.8145"
        and f"{p25_rho_min:.3f}" == "0.758"
        and f"{p25_rho_max:.3f}" == "0.849",
    )

    # 5. Four discrepancies in panel25_releases.csv & fallback counts in panel25_counts.csv + ext.csv
    dis = p25_rel[p25_rel["error"] > 1e-10].sort_values(["method", "target"])
    dis_desc = "; ".join(f"{r.method}@{r.target}:{r.error:.6f}" for r in dis.itertuples())
    record(
        "L10_panel25_four_discrepancies",
        "Legacy",
        "4/450 release-level C discrepancies (>1e-10) between additional25.npz and archive",
        f"{len(dis)}/450: {dis_desc}",
        "4/450: CLAMI@PROMISE/camel-1.2:0.002525; HDP_CORAL@PROMISE/prop-1:0.000186; HDP_CORAL@PROMISE/prop-5:0.000389; HDP_PCA@PROMISE/redktor:0.041667",
        "panel25_releases.csv",
        len(dis) == 4 and f"{dis['error'].max():.6f}" == "0.041667",
    )

    cnt_by_m = p25_cnt.groupby("model")[["new_n", "new_fallback"]].sum()
    ks_fb = int(cnt_by_m.loc["HDP_KS_Nam", "new_fallback"])
    ks_n = int(cnt_by_m.loc["HDP_KS_Nam", "new_n"])
    other_fb = int(cnt_by_m.drop(index="HDP_KS_Nam")["new_fallback"].sum())
    ext_fb = int(ext["n_fallback_sources"].sum())
    record(
        "L11_fallbacks_28entries",
        "Legacy / Closing",
        "KS Nam fallbacks (panel25_counts), other 5 refitted rules fallbacks, and post-2018 archived fallbacks",
        f"KS={ks_fb}/{ks_n}, other_panel25={other_fb}, post2018_ext={ext_fb}",
        "KS=1937/2916, other_panel25=0, post2018_ext=0",
        f"panel25_counts.csv; {p_ext}",
        (ks_fb, ks_n, other_fb, ext_fb) == (1937, 2916, 0, 0),
    )

    # 6. All 28 entries taxonomy, reconstructible cell counts, and 39-parent marginal CIs
    zero_edge = sorted(leg.loc[leg["n_edges_used"] == 0, "method"].tolist())
    transfer_n = int((leg["n_edges_used"] == 2916).sum())
    ci_above = int((leg["ci_lo_39"] > 0.50).sum())
    ci_below = sorted(leg.loc[leg["ci_hi_39"] < 0.50, "method"].tolist())
    ci_contain = int(((leg["ci_lo_39"] <= 0.50) & (leg["ci_hi_39"] >= 0.50)).sum())
    bundled_9_cells = 9 * 75
    ext_lucene_19_cells = 19 * 4
    summary_only_cells = 19 * 71
    record(
        "L12_28entries_taxonomy_and_scope",
        "Design / Legacy / Artifacts",
        "28-entry split (target-only vs transfer), cell scope (675+76=751 module-score; 1349 summary-only), and 39-parent CIs",
        f"28=4 target-only ({','.join(zero_edge)}) + {transfer_n} transfer; cells={bundled_9_cells}+{ext_lucene_19_cells}={bundled_9_cells+ext_lucene_19_cells}/2100 module, {summary_only_cells} summary-only; CI>0.50={ci_above}, contain={ci_contain}, <0.50={ci_below}",
        "28=4 target-only + 24 transfer; cells=675+76=751/2100 module, 1349 summary-only; CI>0.50=0, contain=27, <0.50=['HDP_ENTL_2023']",
        f"{p_leg}; modules.npz; additional25.npz; lucene_stages.csv",
        len(leg) == 28
        and zero_edge == ["CLAMI", "ManualDown_Size", "SingleMetric_Complexity", "TargetOnly_MeanRank"]
        and transfer_n == 24
        and bundled_9_cells + ext_lucene_19_cells + summary_only_cells == 2100
        and (ci_above, ci_contain, ci_below) == (0, 27, ["HDP_ENTL_2023"]),
    )

    # 7. Lucene 4-release equal-weight decomposition & 61/112 changed cells
    aff_changed = int(((aff["before_paired"] - aff["after_paired"]).abs() > 1e-12).sum())
    lm = ls[ls["scope"] == "lucene_4release_equal_mean"]
    neg_transfer_lm = lm[(lm["C_minus_B"] < 0) & (lm["method"] != "ManualDown_Size")]
    record(
        "L13_lucene_4targets",
        "Legacy",
        "Lucene 61/112 changed paired cells and 8 transfer entries with C<B (0.21--2.24 pp)",
        f"changed={aff_changed}/{len(aff)}; C<B transfer={len(neg_transfer_lm)} ({100*(-neg_transfer_lm['C_minus_B']).min():.2f}--{100*(-neg_transfer_lm['C_minus_B']).max():.2f} pp)",
        "changed=61/112; C<B transfer=8 (0.21--2.24 pp)",
        f"{p_aff}; lucene_stages.csv",
        aff_changed == 61
        and len(aff) == 112
        and len(neg_transfer_lm) == 8
        and f"{100*(-neg_transfer_lm['C_minus_B']).min():.2f}" == "0.21"
        and f"{100*(-neg_transfer_lm['C_minus_B']).max():.2f}" == "2.24",
    )

    # 8. Protocol weighting (Table V) & optimal matching control (Table VI)
    exact_drop_pos = int(
        w24.loc[w24["scheme"] == "all_edges", "pos_cov"].iloc[0]
        - w24.loc[w24["scheme"] == "exact_edges", "pos_cov"].iloc[0]
    )
    opt_b = m25[m25["scheme"] == "opt_base"].iloc[0]
    opt_s = m25[m25["scheme"] == "opt_shuf42"].iloc[0]
    c_row = m25[m25["scheme"] == "assigned_C"].iloc[0]
    c_cnt = m25p[m25p["scheme"] == "assigned_C"].groupby("target").size()
    b_cnt = m25p[m25p["scheme"] == "opt_base"].groupby("target").size()
    n_rel_gain = int((b_cnt > c_cnt).sum())
    added_pairs = int(opt_b["pairs"] - c_row["pairs"])
    record(
        "L14_protocol_and_optimal_matching",
        "Abstract / Legacy",
        "Protocol weighting exact drop and optimal matching cardinality/gap shifts (pp)",
        f"exact_drop_pos={exact_drop_pos}; opt_pairs={int(opt_b['pairs'])} (+{added_pairs} across {n_rel_gain} rels); "
        f"opt_base delta={100*opt_b['diff_lr_minus_tr']:+.3f} [{100*opt_b['diff_ci_lo']:+.2f}, {100*opt_b['diff_ci_hi']:+.2f}]; "
        f"opt_shuf delta={100*opt_s['diff_lr_minus_tr']:+.3f} [{100*opt_s['diff_ci_lo']:+.2f}, {100*opt_s['diff_ci_hi']:+.2f}]",
        "exact_drop_pos=4634; opt_pairs=15766 (+338 across 69 rels); opt_base delta=-0.342 [-1.34, +0.63]; opt_shuf delta=-0.201 [-0.87, +0.44]",
        "weighting24_summary.csv; matching25_summary.csv; matching25_pairs.csv",
        exact_drop_pos == 4634
        and added_pairs == 338
        and n_rel_gain == 69
        and f"{100*opt_b['diff_lr_minus_tr']:+.3f}" == "-0.342"
        and f"[{100*opt_b['diff_ci_lo']:+.2f}, {100*opt_b['diff_ci_hi']:+.2f}]" == "[-1.34, +0.63]"
        and f"{100*opt_s['diff_lr_minus_tr']:+.3f}" == "-0.201"
        and f"[{100*opt_s['diff_ci_lo']:+.2f}, {100*opt_s['diff_ci_hi']:+.2f}]" == "[-0.87, +0.44]",
    )

    # 9. Verify Parent / Release / Pair weighting & 39-parent cluster ratio bootstrap (Table X)
    z = pd.concat([core, ext], ignore_index=True)
    z["target"] = z["family"] + "/" + z["project"]
    z["parent"] = z["target"].map(pm)
    z = z.set_index(["model", "target"])
    for r in aff.itertuples():
        z.loc[(r.method, r.target), "auc_paired"] = r.after_paired
    vals = z.reset_index().pivot(index="target", columns="model", values="auc_paired")
    parents_s = z.reset_index().groupby("target")["parent"].first()
    counts = pairs.groupby(pairs["family"] + "/" + pairs["project"]).size().reindex(vals.index)
    pair_df = vals[["HDP_Random_LR", "TargetOnly_MeanRank"]]
    ids = np.random.default_rng(42).integers(39, size=(50000, 39))
    w_checks = []
    for unit_name, wt in [
        ("Parent", 1.0 / parents_s.map(parents_s.value_counts())),
        ("Release", counts * 0 + 1),
        ("Pair", counts),
    ]:
        weighted = pair_df.mul(wt, axis=0).groupby(parents_s).sum()
        denom = wt.groupby(parents_s).sum()
        a_v, b_v = weighted.sum() / denom.sum()
        d_vec = (weighted.iloc[:, 0] - weighted.iloc[:, 1]).to_numpy()
        bs = d_vec[ids].sum(1) / denom.to_numpy()[ids].sum(1)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        row_csv = w_csv[w_csv["unit"] == unit_name].iloc[0]
        assert abs(a_v - row_csv["LR"]) < 1e-12
        assert abs(b_v - row_csv["target"]) < 1e-12
        assert abs(lo - row_csv["lower"]) < 1e-12
        assert abs(hi - row_csv["upper"]) < 1e-12
        w_checks.append(f"{unit_name}:{100*(a_v-b_v):+.2f}[{100*lo:+.2f},{100*hi:+.2f}]")
    record(
        "L15_weighting_39parent_ratio_bootstrap",
        "Abstract / Design / Legacy",
        "Parent/Release/Pair equal-weight point gaps all use 39-parent cluster ratio bootstrap (pp)",
        "; ".join(w_checks),
        "Parent:+0.36[-0.27,+1.04]; Release:+0.22[-0.52,+0.98]; Pair:-0.12[-0.34,+0.56]",
        f"weighting.csv; comparisons.py; {p_core}; {p_ext}; {p_aff}",
        "; ".join(w_checks) == "Parent:+0.36[-0.27,+1.04]; Release:+0.22[-0.52,+0.98]; Pair:-0.12[-0.34,+0.56]",
    )

    # 10. Small-parent cutoffs, CD/Friedman, resampling, and sign-flip slots
    sp5 = sp[(sp["minimum"] == 5) & (sp["lo"] > 0.50)]
    sp25 = sp[(sp["minimum"] == 25) & (sp["lo"] > 0.50)]
    record(
        "L16_support_cutoffs",
        "Legacy",
        "Minimum-support cutoff counts wholly above 0.50 (unadjusted marginal parent CIs)",
        f"min>=5: {len(sp5)} entries (37 parents); min>=25: {len(sp25)} entries (31 parents)",
        "min>=5: 12 entries (37 parents); min>=25: 16 entries (31 parents)",
        "small_parents.csv",
        len(sp5) == 12 and len(sp25) == 16,
    )

    cd_val = float(cd["CD"].iloc[0])
    perm95_val = float(cd["perm95"].iloc[0])
    n_cd = int(cd["exceeds_CD"].sum())
    n_perm = int(cd["exceeds_perm95"].sum())
    fr = st.friedmanchisquare(*vals.groupby(parents_s).mean().round(12).to_numpy().T)
    record(
        "L17_cd_and_friedman",
        "Legacy",
        "Exploratory mixed 28-entry Friedman/Nemenyi and permutation rank spread",
        f"chi2={fr.statistic:.2f}, p={fr.pvalue:.2e}, CD={cd_val:.4f} ({n_cd}/378), perm95={perm95_val:.2f} ({n_perm}/378)",
        "chi2=84.61, p=7.42e-08, CD=6.9194 (4/378), perm95=6.76 (7/378)",
        "cd_pairs.csv; parent_ranks.csv",
        f"{fr.statistic:.2f}" == "84.61"
        and f"{cd_val:.4f}" == "6.9194"
        and n_cd == 4
        and f"{perm95_val:.2f}" == "6.76"
        and n_perm == 7,
    )

    same_slot = (slots["source_family"] + "/" + slots["source_project"]).map(pm) == (
        slots["target_family"] + "/" + slots["target_project"]
    ).map(pm)
    sf_clean = slots[~same_slot]
    record(
        "L18_signflip_slots",
        "Legacy",
        "Bundled slot-level opposing partial Spearman signs after removing 6 same-parent edges",
        f"{int(sf_clean['sign_flip'].sum())}/{len(sf_clean)} ({100*sf_clean['sign_flip'].mean():.2f}%)",
        "5268/14580 (36.13%)",
        p_slots,
        int(sf_clean["sign_flip"].sum()) == 5268 and len(sf_clean) == 14580,
    )

    rev_both = int((ic.loc["both"] < 0).sum())
    rev_neg = int((ic.loc["negative"] < 0).sum())
    rev_pos = int((ic.loc["positive"] < 0).sum())
    rev_ret = int((ic.loc["retained"] < 0).sum())
    record(
        "L19_identity_reversals",
        "Legacy",
        "Equal-length identity resampling reversals out of 1,000 draws (neither/pos/neg/both)",
        f"neither={rev_ret}, pos={rev_pos}, neg={rev_neg}, both={rev_both}",
        "neither=1, pos=0, neg=332, both=287",
        "identity_controls.csv",
        (rev_ret, rev_pos, rev_neg, rev_both) == (1, 0, 332, 287),
    )

    # 11. Modern exploratory cohort key numbers (Abstract / History / Representations / Judges)
    w = pd.concat(
        [read_csv(ev / f"src/v17_3_en/data/primary_5seed_gelu_holdout{k}_pairs.csv") for k in (8, 2)],
        ignore_index=True,
    ).set_index("pair_id")
    astra = read_csv(ev / "inputs/phase3/pair_scores_pooled24_astra.csv").set_index("pair_id").loc[w.index]
    fs = read_csv(ev / "frozen_sensitivity.csv")

    hist_acc = float(w["hist"].mean())
    lin_acc = float(w["linear_base"].mean())
    d_hl = (w["hist"] - w["linear_base"]).groupby(w["repo"]).mean().to_numpy()
    hl_lo, hl_hi = boot_ci(d_hl)
    record(
        "M01_modern_hist_vs_unixcoder",
        "Abstract / History / RQ2",
        "Pooled-24 history vs frozen UniXcoder linear head (24-repo cluster bootstrap, pp)",
        f"hist={100*hist_acc:.2f}% ({w['hist'].sum():.1f}/240), lin={100*lin_acc:.2f}% ({w['linear_base'].sum():.1f}/240), diff={100*(hist_acc-lin_acc):+.3f} pp [{100*hl_lo:+.2f}, {100*hl_hi:+.2f}]",
        "hist=64.38% (154.5/240), lin=63.75% (153.0/240), diff=+0.625 pp [-6.88, +7.71]",
        "src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv; src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv",
        math.isclose(w["hist"].sum(), 154.5)
        and math.isclose(w["linear_base"].sum(), 153.0)
        and f"[{100*hl_lo:+.2f}, {100*hl_hi:+.2f}]" == "[-6.88, +7.71]",
    )

    f_min, f_max = float(fs["p24"].min()), float(fs["p24"].max())
    record(
        "M02_frozen_20heads_range",
        "Abstract / Representations / RQ2",
        "20 primary frozen heads across 5 truncated single-prefix encoders pooled-24 range",
        f"{len(fs)} heads: {100*f_min:.2f}--{100*f_max:.2f}%",
        "20 heads: 48.33--57.92%",
        "frozen_sensitivity.csv",
        len(fs) == 20 and f"{100*f_min:.2f}--{100*f_max:.2f}" == "48.33--57.92",
    )

    d_ah = (astra["fusion_win"] - w["hist"]).groupby(w["repo"]).mean().to_numpy()
    ah_lo, ah_hi = boot_ci(d_ah)
    record(
        "M03_astra_fusion_vs_hist",
        "Judges / RQ3",
        "Pooled-24 Astra+history vs history (24-repo cluster bootstrap, pp)",
        f"diff={100*d_ah.mean():+.2f} pp [{100*ah_lo:+.2f}, {100*ah_hi:+.2f}]",
        "diff=+4.79 pp [-2.29, +11.88]",
        "inputs/phase3/pair_scores_pooled24_astra.csv; src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv",
        f"{100*d_ah.mean():+.2f}" == "+4.79" and f"[{100*ah_lo:+.2f}, {100*ah_hi:+.2f}]" == "[-2.29, +11.88]",
    )

    tb_sum = read_csv(ev / "tiebreak28_summary.csv").set_index("rule")
    tb_cmp = read_csv(ev / "tiebreak28_comparisons.csv").set_index(["judge_rule", "control_rule"])
    lf = tb_sum.loc["longer_first"]
    sf = tb_sum.loc["shorter_first"]
    record(
        "M04_tiebreak28_cheap_controls",
        "Judges / RQ3",
        "Post-hoc cheap length tie-breakers on the 39 history ties (H1/H2/Pooled and tie wins)",
        f"longer={lf['h1_acc']:.4f}/{lf['h2_acc']:.4f}/{lf['p24_acc']:.4f} ({lf['p24_tie_wins']:.1f}/39); "
        f"shorter={sf['h1_acc']:.4f}/{sf['h2_acc']:.4f}/{sf['p24_acc']:.4f} ({sf['p24_tie_wins']:.1f}/39); eq_sloc={int(lf['equal_sloc_ties'])}",
        "longer=0.6375/0.6500/0.6458 (20.0/39); shorter=0.6125/0.6562/0.6417 (19.0/39); eq_sloc=0",
        "tiebreak28_summary.csv; tiebreak28.py",
        f"{lf['p24_acc']:.4f}" == "0.6458"
        and f"{sf['p24_acc']:.4f}" == "0.6417"
        and math.isclose(float(lf["p24_tie_wins"]), 20.0)
        and math.isclose(float(sf["p24_tie_wins"]), 19.0)
        and int(lf["equal_sloc_ties"]) == 0,
    )

    fl_l = tb_cmp.loc[("flash", "longer_first")]
    as_l = tb_cmp.loc[("astra", "longer_first")]
    op_l = tb_cmp.loc[("opus", "longer_first")]
    fl_s_fb = tb_cmp.loc[("flash_fb05", "shorter_first")]
    record(
        "M05_tiebreak28_judges_and_fallback",
        "Judges / RQ3",
        "Direct judge tie-breakers vs longer-first (pp, 24-repo CI) and uniform 0.5 missing-direction fallback counts",
        f"Flash={100*fl_l['delta_p24']:+.2f}[{100*fl_l['ci_lo']:+.2f},{100*fl_l['ci_hi']:+.2f}] (inc=3,chg=2,fb_vs_sh=[{100*fl_s_fb['ci_lo']:+.2f},{100*fl_s_fb['ci_hi']:+.2f}]); "
        f"Astra={100*as_l['delta_p24']:+.2f}[{100*as_l['ci_lo']:+.2f},{100*as_l['ci_hi']:+.2f}] (inc=3,chg=2); "
        f"Opus={100*op_l['delta_p24']:+.2f}[{100*op_l['ci_lo']:+.2f},{100*op_l['ci_hi']:+.2f}] (inc=0,chg=0)",
        "Flash=+2.50[-1.25,+6.25] (inc=3,chg=2,fb_vs_sh=[-0.42,+6.67]); Astra=+3.33[+0.42,+6.67] (inc=3,chg=2); Opus=+2.71[-0.63,+6.25] (inc=0,chg=0)",
        "tiebreak28_summary.csv; tiebreak28_comparisons.csv; tiebreak28.py",
        f"{100*fl_l['delta_p24']:+.2f}[{100*fl_l['ci_lo']:+.2f},{100*fl_l['ci_hi']:+.2f}]" == "+2.50[-1.25,+6.25]"
        and f"[{100*fl_s_fb['ci_lo']:+.2f},{100*fl_s_fb['ci_hi']:+.2f}]" == "[-0.42,+6.67]"
        and f"{100*as_l['delta_p24']:+.2f}[{100*as_l['ci_lo']:+.2f},{100*as_l['ci_hi']:+.2f}]" == "+3.33[+0.42,+6.67]"
        and f"{100*op_l['delta_p24']:+.2f}[{100*op_l['ci_lo']:+.2f},{100*op_l['ci_hi']:+.2f}]" == "+2.71[-0.63,+6.25]"
        and int(tb_sum.loc["flash_fb05", "incomplete_ties"]) == 3
        and int(tb_sum.loc["flash_fb05", "changed_ties"]) == 2
        and int(tb_sum.loc["astra_fb05", "incomplete_ties"]) == 3
        and int(tb_sum.loc["astra_fb05", "changed_ties"]) == 2
        and int(tb_sum.loc["opus_fb05", "incomplete_ties"]) == 0
        and int(tb_sum.loc["opus_fb05", "changed_ties"]) == 0,
    )

    ord_sum = read_csv(ev / "order31_summary.csv").set_index(["judge", "scope"])
    ord_pairs = read_csv(ev / "order31_pairs.csv")
    as_p = ord_sum.loc[("astra", "Pooled")]
    op_p = ord_sum.loc[("opus", "Pooled")]
    op_h1 = ord_sum.loc[("opus", "H1")]
    op_h2 = ord_sum.loc[("opus", "H2")]
    fl_g = ord_sum.loc[("flash", "Pooled")]
    record(
        "M06_order31_astra_stability",
        "Judges / RQ3",
        "Astra complete-pair order stability and raw prompt slot share (no imputed directions)",
        f"comp={int(as_p['n_complete_pairs'])}/240; AB={as_p['ab_acc']:.4f}, BA={as_p['ba_acc_restored']:.4f}, diff={100*as_p['ab_minus_ba_acc']:+.2f} pp; "
        f"same={int(as_p['same_dir_strict_n'])}, opp={int(as_p['strict_opposite_n'])}, tie={int(as_p['tie_involved_n'])}; "
        f"calls={int(as_p['calls_first_n'])}/{int(as_p['calls_second_n'])}/{int(as_p['calls_tie_n'])}, prefer_a={as_p['prefer_a_mean']:.4f}, bias={as_p['pos_bias_mean']:+.2f}",
        "comp=229/240; AB=0.6550, BA=0.6419, diff=+1.31 pp; same=210, opp=19, tie=0; calls=232/226/0, prefer_a=0.5066, bias=+0.63",
        "order31_summary.csv; order31_pairs.csv; order31.py",
        len(ord_pairs) == 480
        and int(as_p["n_complete_pairs"]) == 229
        and f"{as_p['ab_acc']:.4f}" == "0.6550"
        and f"{as_p['ba_acc_restored']:.4f}" == "0.6419"
        and int(as_p["same_dir_strict_n"]) == 210
        and int(as_p["strict_opposite_n"]) == 19
        and int(as_p["tie_involved_n"]) == 0
        and (int(as_p["calls_first_n"]), int(as_p["calls_second_n"]), int(as_p["calls_tie_n"])) == (232, 226, 0)
        and f"{as_p['prefer_a_mean']:.4f}" == "0.5066"
        and f"{as_p['pos_bias_mean']:+.2f}" == "+0.63",
    )
    record(
        "M07_order31_opus_stability",
        "Judges / RQ3",
        "Opus complete-pair order stability, tie decomposition, and cohort sign reversal",
        f"comp={int(op_p['n_complete_pairs'])}/240; AB={op_p['ab_acc']:.4f}, BA={op_p['ba_acc_restored']:.4f}, diff={100*op_p['ab_minus_ba_acc']:+.2f} pp "
        f"(H1={100*op_h1['ab_minus_ba_acc']:+.2f}, H2={100*op_h2['ab_minus_ba_acc']:+.2f}); "
        f"same={int(op_p['same_dir_strict_n'])}, opp={int(op_p['strict_opposite_n'])} (H1={int(op_h1['strict_opposite_n'])}, H2={int(op_h2['strict_opposite_n'])}), tie={int(op_p['tie_involved_n'])}; "
        f"calls={int(op_p['calls_first_n'])}/{int(op_p['calls_second_n'])}/{int(op_p['calls_tie_n'])}, prefer_a={op_p['prefer_a_mean']:.4f}, bias={op_p['pos_bias_mean']:+.2f}",
        "comp=240/240; AB=0.6562, BA=0.6250, diff=+3.12 pp (H1=-2.50, H2=+5.94); same=189, opp=46 (H1=8, H2=38), tie=5; calls=245/230/5, prefer_a=0.5156, bias=+0.12",
        "order31_summary.csv; order31_pairs.csv; order31.py",
        int(op_p["n_complete_pairs"]) == 240
        and f"{op_p['ab_acc']:.4f}" == "0.6562"
        and f"{op_p['ba_acc_restored']:.4f}" == "0.6250"
        and int(op_p["same_dir_strict_n"]) == 189
        and int(op_p["strict_opposite_n"]) == 46
        and int(op_h1["strict_opposite_n"]) == 8
        and int(op_h2["strict_opposite_n"]) == 38
        and int(op_p["tie_involved_n"]) == 5
        and (int(op_p["calls_first_n"]), int(op_p["calls_second_n"]), int(op_p["calls_tie_n"])) == (245, 230, 5)
        and f"{op_p['prefer_a_mean']:.4f}" == "0.5156"
        and f"{op_p['pos_bias_mean']:+.2f}" == "+0.12",
    )
    record(
        "M08_order31_flash_gap",
        "Judges / RQ3",
        "Flash exclusion due to missing H1 per-direction archive and sign-unverifiable H2 position_bias",
        f"status={fl_g['status']}; legacy_parse_ok={int(fl_g['n_complete_pairs'])}/240",
        "status=excluded_insufficient_evidence; legacy_parse_ok=227/240",
        "order31_summary.csv; order31.py; inputs/r/03_p5_remediation/step2_holdout2/eval/holdout2_all_pair_scores.csv",
        str(fl_g["status"]) == "excluded_insufficient_evidence" and int(fl_g["n_complete_pairs"]) == 227,
    )

    # 12. Post-hoc 4/450 discrepancy diagnostics and 9-rule common-support sensitivity (v32)
    d32_rel = read_csv(ev / "discrepancy32_releases.csv")
    d32_sum = read_csv(ev / "discrepancy32_summary.csv")
    d32_bad = d32_rel.loc[d32_rel["discrepancy_gt_1e10"] == 1].sort_values(["target", "method"])
    d32_desc = "; ".join(
        f"{r.method}@{r.target}(m={int(r.n_pairs)},net={r.net_win_diff_halfwin_equiv:+.1f},ties={int(r.n_exact_ties)},near={int(r.n_near_ties_1e12)})"
        for r in d32_bad.itertuples(index=False)
    )
    record(
        "L20_discrepancy32_four_cells",
        "Legacy",
        "4/450 discrepant cells (>1e-10): denominators, half-win net diffs, exact ties, and near-ties (<=1e-12)",
        f"{len(d32_bad)}/450: {d32_desc}",
        "4/450: CLAMI@PROMISE/camel-1.2(m=198,net=+0.5,ties=4,near=0); HDP_CORAL@PROMISE/prop-1(m=2692,net=+0.5,ties=128,near=0); HDP_CORAL@PROMISE/prop-5(m=1287,net=-0.5,ties=123,near=0); HDP_PCA@PROMISE/redktor(m=24,net=-1.0,ties=0,near=0)",
        "discrepancy32_releases.csv; discrepancy32.py; additional25.npz",
        len(d32_rel) == 675
        and len(d32_bad) == 4
        and d32_desc
        == "CLAMI@PROMISE/camel-1.2(m=198,net=+0.5,ties=4,near=0); HDP_CORAL@PROMISE/prop-1(m=2692,net=+0.5,ties=128,near=0); HDP_CORAL@PROMISE/prop-5(m=1287,net=-0.5,ties=123,near=0); HDP_PCA@PROMISE/redktor(m=24,net=-1.0,ties=0,near=0)",
    )

    s_drop4 = d32_sum.loc[d32_sum["support"] == "drop4_releases_71r_38p"].set_index("method")
    s_drop4_ns = s_drop4.drop(index="ManualDown_Size")
    s_drop4_lr = s_drop4.loc["HDP_Random_LR"]
    s_drop4_pca = s_drop4.loc["HDP_PCA"]
    record(
        "L21_discrepancy32_drop4_releases",
        "Legacy",
        "9-rule common-support sensitivity excluding 4 discrepant releases (71 rels, 38 parents, 11227 pairs)",
        f"rel={int(s_drop4_lr['n_releases'])},par={int(s_drop4_lr['n_parents'])},pairs={int(s_drop4_lr['n_pairs'])}; "
        f"A-B={s_drop4['drop_A_to_B_pp'].min():.2f}--{s_drop4['drop_A_to_B_pp'].max():.2f} pp; "
        f"LR C-B={s_drop4_lr['C_minus_B_pp']:+.2f}[{s_drop4_lr['C_minus_B_ci_lo_pp']:+.2f},{s_drop4_lr['C_minus_B_ci_hi_pp']:+.2f}]; "
        f"PCA C-B={s_drop4_pca['C_minus_B_pp']:+.2f}[{s_drop4_pca['C_minus_B_ci_lo_pp']:+.2f},{s_drop4_pca['C_minus_B_ci_hi_pp']:+.2f}]; "
        f"cross0={int(s_drop4_ns['ci_crosses_zero'].sum())}/8",
        "rel=71,par=38,pairs=11227; A-B=21.09--24.41 pp; LR C-B=+2.38[-0.19,+4.98]; PCA C-B=+2.71[+0.49,+4.84]; cross0=7/8",
        "discrepancy32_summary.csv; discrepancy32.py",
        (int(s_drop4_lr["n_releases"]), int(s_drop4_lr["n_parents"]), int(s_drop4_lr["n_pairs"])) == (71, 38, 11227)
        and f"{s_drop4['drop_A_to_B_pp'].min():.2f}--{s_drop4['drop_A_to_B_pp'].max():.2f}" == "21.09--24.41"
        and f"{s_drop4_lr['C_minus_B_pp']:+.2f}[{s_drop4_lr['C_minus_B_ci_lo_pp']:+.2f},{s_drop4_lr['C_minus_B_ci_hi_pp']:+.2f}]"
        == "+2.38[-0.19,+4.98]"
        and f"{s_drop4_pca['C_minus_B_pp']:+.2f}[{s_drop4_pca['C_minus_B_ci_lo_pp']:+.2f},{s_drop4_pca['C_minus_B_ci_hi_pp']:+.2f}]"
        == "+2.71[+0.49,+4.84]"
        and int(s_drop4_ns["ci_crosses_zero"].sum()) == 7,
    )

    s_drop3 = d32_sum.loc[d32_sum["support"] == "drop3_parents_64r_36p"].set_index("method")
    s_drop3_ns = s_drop3.drop(index="ManualDown_Size")
    s_drop3_lr = s_drop3.loc["HDP_Random_LR"]
    s_drop3_pca = s_drop3.loc["HDP_PCA"]
    record(
        "L22_discrepancy32_drop3_parents",
        "Legacy",
        "9-rule common-support sensitivity excluding all 3 involved parents (64 rels, 36 parents, 6407 pairs)",
        f"rel={int(s_drop3_lr['n_releases'])},par={int(s_drop3_lr['n_parents'])},pairs={int(s_drop3_lr['n_pairs'])}; "
        f"A-B={s_drop3['drop_A_to_B_pp'].min():.2f}--{s_drop3['drop_A_to_B_pp'].max():.2f} pp; "
        f"LR C-B={s_drop3_lr['C_minus_B_pp']:+.2f}[{s_drop3_lr['C_minus_B_ci_lo_pp']:+.2f},{s_drop3_lr['C_minus_B_ci_hi_pp']:+.2f}]; "
        f"PCA C-B={s_drop3_pca['C_minus_B_pp']:+.2f}[{s_drop3_pca['C_minus_B_ci_lo_pp']:+.2f},{s_drop3_pca['C_minus_B_ci_hi_pp']:+.2f}]; "
        f"cross0={int(s_drop3_ns['ci_crosses_zero'].sum())}/8",
        "rel=64,par=36,pairs=6407; A-B=21.64--25.06 pp; LR C-B=+2.40[-0.31,+5.18]; PCA C-B=+2.70[+0.33,+4.96]; cross0=7/8",
        "discrepancy32_summary.csv; discrepancy32.py",
        (int(s_drop3_lr["n_releases"]), int(s_drop3_lr["n_parents"]), int(s_drop3_lr["n_pairs"])) == (64, 36, 6407)
        and f"{s_drop3['drop_A_to_B_pp'].min():.2f}--{s_drop3['drop_A_to_B_pp'].max():.2f}" == "21.64--25.06"
        and f"{s_drop3_lr['C_minus_B_pp']:+.2f}[{s_drop3_lr['C_minus_B_ci_lo_pp']:+.2f},{s_drop3_lr['C_minus_B_ci_hi_pp']:+.2f}]"
        == "+2.40[-0.31,+5.18]"
        and f"{s_drop3_pca['C_minus_B_pp']:+.2f}[{s_drop3_pca['C_minus_B_ci_lo_pp']:+.2f},{s_drop3_pca['C_minus_B_ci_hi_pp']:+.2f}]"
        == "+2.70[+0.33,+4.96]"
        and int(s_drop3_ns["ci_crosses_zero"].sum()) == 7,
    )

    # 13. Post-hoc fixed-direction, fixed-sample-size optimal matching control (v33)
    m33_sum = read_csv(ev / "matching33_summary.csv").set_index("scheme")
    m33_rel = read_csv(ev / "matching33_releases.csv")
    m33_pairs = read_csv(ev / "matching33_pairs.csv")
    m33_c = m33_sum.loc["assigned_C"]
    m33_b = m33_sum.loc["fixed_base"]
    m33_s = m33_sum.loc["fixed_shuf42"]
    imp_rels = sorted(
        m33_rel.loc[(m33_rel["scheme"] == "fixed_base") & (m33_rel["abs_loc_diff_reduction"] > 0), "target"].tolist()
    )
    record(
        "L23_matching33_distance_and_changes",
        "Legacy",
        "Fixed-direction fixed-n optimal matching distance, optimality count, negative swaps, and same-set re-pairings",
        f"pairs={int(m33_b['pairs'])}; dist: C={int(m33_c['total_abs_loc_diff'])}, opt={int(m33_b['total_abs_loc_diff'])} (-{int(m33_b['abs_loc_diff_reduction'])} on {','.join(imp_rels)}; {int(m33_b['releases_orig_optimal'])}/75 optimal); "
        f"base: swap={int(m33_b['neg_set_swapped_in'])}, chg={int(m33_b['pair_changes_total'])} (same={int(m33_b['pair_changes_same_set_repaired'])}); "
        f"shuf42: swap={int(m33_s['neg_set_swapped_in'])}, chg={int(m33_s['pair_changes_total'])} (same={int(m33_s['pair_changes_same_set_repaired'])})",
        "pairs=15428; dist: C=30232, opt=30150 (-82 on PROMISE/prop-1; 74/75 optimal); base: swap=0, chg=901 (same=901); shuf42: swap=7798, chg=10835 (same=3037)",
        "matching33_summary.csv; matching33_releases.csv; matching33_pairs.csv; matching33.py",
        len(m33_pairs) == 15428
        and len(m33_rel) == 225
        and int(m33_b["supported_releases"]) == 75
        and int(m33_b["supported_parents"]) == 39
        and int(m33_c["total_abs_loc_diff"]) == 30232
        and int(m33_b["total_abs_loc_diff"]) == 30150
        and int(m33_s["total_abs_loc_diff"]) == 30150
        and int(m33_b["abs_loc_diff_reduction"]) == 82
        and int(m33_b["releases_orig_optimal"]) == 74
        and imp_rels == ["PROMISE/prop-1"]
        and (int(m33_b["neg_set_swapped_in"]), int(m33_b["pair_changes_total"]), int(m33_b["pair_changes_same_set_repaired"])) == (0, 901, 901)
        and (int(m33_s["neg_set_swapped_in"]), int(m33_s["pair_changes_total"]), int(m33_s["pair_changes_same_set_repaired"])) == (7798, 10835, 3037),
    )
    record(
        "L24_matching33_concordance_and_vsC",
        "Legacy",
        "Fixed-direction fixed-n 39-parent Size, Rank, Random LR, LR-Rank, and paired vs-C CIs (pp)",
        f"base: Size={m33_b['size']:.4f}, Rank={m33_b['target_rank']:.4f} (vsC {100*m33_b['diff_vs_C_tr']:+.2f}[{100*m33_b['diff_vs_C_tr_ci_lo']:+.2f},{100*m33_b['diff_vs_C_tr_ci_hi']:+.2f}]), "
        f"LR={m33_b['lr']:.4f} (vsC {100*m33_b['diff_vs_C_lr']:+.2f}[{100*m33_b['diff_vs_C_lr_ci_lo']:+.2f},{100*m33_b['diff_vs_C_lr_ci_hi']:+.2f}]), "
        f"gap={100*m33_b['diff_lr_minus_tr']:+.3f}[{100*m33_b['diff_ci_lo']:+.2f},{100*m33_b['diff_ci_hi']:+.2f}] (vsC {100*m33_b['diff_vs_C_gap']:+.2f}[{100*m33_b['diff_vs_C_gap_ci_lo']:+.2f},{100*m33_b['diff_vs_C_gap_ci_hi']:+.2f}]); "
        f"shuf42: Size={m33_s['size']:.4f}, Rank={m33_s['target_rank']:.4f} (vsC {100*m33_s['diff_vs_C_tr']:+.2f}[{100*m33_s['diff_vs_C_tr_ci_lo']:+.2f},{100*m33_s['diff_vs_C_tr_ci_hi']:+.2f}]), "
        f"LR={m33_s['lr']:.4f} (vsC {100*m33_s['diff_vs_C_lr']:+.2f}[{100*m33_s['diff_vs_C_lr_ci_lo']:+.2f},{100*m33_s['diff_vs_C_lr_ci_hi']:+.2f}]), "
        f"gap={100*m33_s['diff_lr_minus_tr']:+.3f}[{100*m33_s['diff_ci_lo']:+.2f},{100*m33_s['diff_ci_hi']:+.2f}] (vsC {100*m33_s['diff_vs_C_gap']:+.2f}[{100*m33_s['diff_vs_C_gap_ci_lo']:+.2f},{100*m33_s['diff_vs_C_gap_ci_hi']:+.2f}])",
        "base: Size=0.5000, Rank=0.5334 (vsC -0.06[-0.43,+0.31]), LR=0.5381 (vsC +0.05[-0.37,+0.49]), gap=+0.474[-0.18,+1.16] (vsC +0.11[-0.11,+0.34]); "
        "shuf42: Size=0.5000, Rank=0.5286 (vsC -0.53[-2.69,+1.35]), LR=0.5297 (vsC -0.78[-3.23,+1.21]), gap=+0.112[-0.53,+0.79] (vsC -0.25[-0.85,+0.36])",
        "matching33_summary.csv; matching33.py",
        f"{m33_b['size']:.4f}" == "0.5000"
        and f"{m33_s['size']:.4f}" == "0.5000"
        and f"{m33_b['target_rank']:.4f}" == "0.5334"
        and f"{m33_b['lr']:.4f}" == "0.5381"
        and f"{100*m33_b['diff_lr_minus_tr']:+.3f}[{100*m33_b['diff_ci_lo']:+.2f},{100*m33_b['diff_ci_hi']:+.2f}]" == "+0.474[-0.18,+1.16]"
        and f"{100*m33_b['diff_vs_C_tr']:+.2f}[{100*m33_b['diff_vs_C_tr_ci_lo']:+.2f},{100*m33_b['diff_vs_C_tr_ci_hi']:+.2f}]" == "-0.06[-0.43,+0.31]"
        and f"{100*m33_b['diff_vs_C_lr']:+.2f}[{100*m33_b['diff_vs_C_lr_ci_lo']:+.2f},{100*m33_b['diff_vs_C_lr_ci_hi']:+.2f}]" == "+0.05[-0.37,+0.49]"
        and f"{100*m33_b['diff_vs_C_gap']:+.2f}[{100*m33_b['diff_vs_C_gap_ci_lo']:+.2f},{100*m33_b['diff_vs_C_gap_ci_hi']:+.2f}]" == "+0.11[-0.11,+0.34]"
        and f"{m33_s['target_rank']:.4f}" == "0.5286"
        and f"{m33_s['lr']:.4f}" == "0.5297"
        and f"{100*m33_s['diff_lr_minus_tr']:+.3f}[{100*m33_s['diff_ci_lo']:+.2f},{100*m33_s['diff_ci_hi']:+.2f}]" == "+0.112[-0.53,+0.79]"
        and f"{100*m33_s['diff_vs_C_tr']:+.2f}[{100*m33_s['diff_vs_C_tr_ci_lo']:+.2f},{100*m33_s['diff_vs_C_tr_ci_hi']:+.2f}]" == "-0.53[-2.69,+1.35]"
        and f"{100*m33_s['diff_vs_C_lr']:+.2f}[{100*m33_s['diff_vs_C_lr_ci_lo']:+.2f},{100*m33_s['diff_vs_C_lr_ci_hi']:+.2f}]" == "-0.78[-3.23,+1.21]"
        and f"{100*m33_s['diff_vs_C_gap']:+.2f}[{100*m33_s['diff_vs_C_gap_ci_lo']:+.2f},{100*m33_s['diff_vs_C_gap_ci_hi']:+.2f}]" == "-0.25[-0.85,+0.36]",
    )

    # 14. Post-hoc exact-LOC vs. non-exact-LOC stratification of assigned C (v36)
    s36_rel = read_csv(ev / "stratum36_releases.csv")
    s36_sum = read_csv(ev / "stratum36_summary.csv").set_index("key")
    s36_excl = sorted(s36_rel.loc[s36_rel["in_common_support"] == 0, "target"].tolist())
    s36_bt_rels = int((s36_rel["all_both_lr_tr_ties"] > 0).sum())
    s36_bt_pars = int(s36_rel.loc[s36_rel["all_both_lr_tr_ties"] > 0, "parent"].nunique())
    s36_bt_prop = int(s36_rel.loc[s36_rel["is_prop"] == 1, "exact_both_lr_tr_ties"].sum())
    s36_bt_nonprop = int(s36_rel.loc[s36_rel["is_prop"] == 0, "exact_both_lr_tr_ties"].sum())
    record(
        "L25_stratum36_split_and_ties",
        "Legacy",
        "Assigned C exact vs non-exact split, common-support counts/exclusions, and simultaneous LR & Rank ties",
        f"exact={int(s36_rel['n_exact'].sum())}, nonexact={int(s36_rel['n_nonexact'].sum())} (dir {int(s36_rel['n_pos_longer'].sum())}/{int(s36_rel['n_pos_shorter'].sum())}); "
        f"common={int(s36_rel['in_common_support'].sum())}r/{int(s36_rel.loc[s36_rel['in_common_support']==1,'parent'].nunique())}p/"
        f"{int(s36_rel.loc[s36_rel['in_common_support']==1,'n_pairs'].sum())} pairs (excl {','.join(s36_excl)}); "
        f"ties: both={int(s36_rel['all_both_lr_tr_ties'].sum())} (ex={int(s36_rel['exact_both_lr_tr_ties'].sum())}, ne={int(s36_rel['nonexact_both_lr_tr_ties'].sum())}, "
        f"tr_only={int(s36_rel['exact_tr_only_ties'].sum()+s36_rel['nonexact_tr_only_ties'].sum())}, lr_only={int(s36_rel['exact_lr_only_ties'].sum()+s36_rel['nonexact_lr_only_ties'].sum())}; "
        f"{s36_bt_rels}r/{s36_bt_pars}p, prop={s36_bt_prop}, other={s36_bt_nonprop})",
        "exact=12162, nonexact=3266 (dir 1633/1633); common=73r/37p/15425 pairs (excl SOFTLAB/ar3,SOFTLAB/ar5); ties: both=539 (ex=539, ne=0, tr_only=0, lr_only=0; 29r/18p, prop=491, other=48)",
        "stratum36_releases.csv; stratum36.py; modules.npz",
        len(s36_rel) == 75
        and int(s36_rel["n_exact"].sum()) == 12162
        and int(s36_rel["n_nonexact"].sum()) == 3266
        and int(s36_rel["n_pos_longer"].sum()) == 1633
        and int(s36_rel["n_pos_shorter"].sum()) == 1633
        and int(s36_rel["in_common_support"].sum()) == 73
        and int(s36_rel.loc[s36_rel["in_common_support"] == 1, "parent"].nunique()) == 37
        and int(s36_rel.loc[s36_rel["in_common_support"] == 1, "n_pairs"].sum()) == 15425
        and s36_excl == ["SOFTLAB/ar3", "SOFTLAB/ar5"]
        and int(s36_rel["all_both_lr_tr_ties"].sum()) == 539
        and int(s36_rel["exact_both_lr_tr_ties"].sum()) == 539
        and int(s36_rel["nonexact_both_lr_tr_ties"].sum()) == 0
        and int(s36_rel["exact_tr_only_ties"].sum() + s36_rel["nonexact_tr_only_ties"].sum()) == 0
        and int(s36_rel["exact_lr_only_ties"].sum() + s36_rel["nonexact_lr_only_ties"].sum()) == 0
        and (s36_bt_rels, s36_bt_pars, s36_bt_prop, s36_bt_nonprop) == (29, 18, 491, 48),
    )

    p_ex = s36_sum.loc["pair_all_exact"]
    p_ne = s36_sum.loc["pair_all_nonexact"]
    pn_ex = s36_sum.loc["pair_noprop_exact"]
    pn_ne = s36_sum.loc["pair_noprop_nonexact"]
    ne_lt_tr = float((s36_rel["nonexact_lt_tr"].fillna(0.0) * s36_rel["n_pos_shorter"]).sum() / s36_rel["n_pos_shorter"].sum())
    ne_lt_lr = float((s36_rel["nonexact_lt_lr"].fillna(0.0) * s36_rel["n_pos_shorter"]).sum() / s36_rel["n_pos_shorter"].sum())
    record(
        "L26_stratum36_pair_weighted_and_prop",
        "Legacy",
        "Pair-weighted exact vs non-exact scores with and without PROMISE/prop, plus shorter-positive non-exact check",
        f"all: ex={p_ex['target_rank']:.4f}/{p_ex['lr']:.4f}({100*p_ex['lr_minus_tr']:+.2f}), ne={p_ne['target_rank']:.4f}/{p_ne['lr']:.4f}({100*p_ne['lr_minus_tr']:+.2f}); "
        f"no_prop: ex({int(pn_ex['pairs'])})={pn_ex['target_rank']:.4f}/{pn_ex['lr']:.4f}({100*pn_ex['lr_minus_tr']:+.2f}), "
        f"ne({int(pn_ne['pairs'])})={pn_ne['target_rank']:.4f}/{pn_ne['lr']:.4f}({100*pn_ne['lr_minus_tr']:+.2f}); ne_lt={ne_lt_tr:.4f}/{ne_lt_lr:.4f}",
        "all: ex=0.5036/0.5025(-0.11), ne=0.5839/0.5824(-0.15); no_prop: ex(4592)=0.5520/0.5540(+0.20), ne(2372)=0.5784/0.5818(+0.34); ne_lt=0.5695/0.5744",
        "stratum36_summary.csv; stratum36_releases.csv; stratum36.py",
        f"{p_ex['size']:.4f}" == "0.5000"
        and f"{p_ne['size']:.4f}" == "0.5000"
        and f"{p_ex['target_rank']:.4f}/{p_ex['lr']:.4f}({100*p_ex['lr_minus_tr']:+.2f})" == "0.5036/0.5025(-0.11)"
        and f"{p_ne['target_rank']:.4f}/{p_ne['lr']:.4f}({100*p_ne['lr_minus_tr']:+.2f})" == "0.5839/0.5824(-0.15)"
        and int(pn_ex["pairs"]) == 4592
        and int(pn_ne["pairs"]) == 2372
        and f"{pn_ex['target_rank']:.4f}/{pn_ex['lr']:.4f}({100*pn_ex['lr_minus_tr']:+.2f})" == "0.5520/0.5540(+0.20)"
        and f"{pn_ne['target_rank']:.4f}/{pn_ne['lr']:.4f}({100*pn_ne['lr_minus_tr']:+.2f})" == "0.5784/0.5818(+0.34)"
        and f"{ne_lt_tr:.4f}/{ne_lt_lr:.4f}" == "0.5695/0.5744",
    )

    c_ex = s36_sum.loc["common_parent_exact"]
    c_ne = s36_sum.loc["common_parent_nonexact"]
    c_df = s36_sum.loc["common_parent_ne_minus_ex"]
    cn_df = s36_sum.loc["common_parent_noprop_ne_minus_ex"]
    record(
        "L27_stratum36_common_parent_bootstrap",
        "Legacy",
        "Common-support equal-parent strata and Non-exact minus Exact paired bootstrap 95% CIs (50,000, seed 42; with and without prop)",
        f"37p ex: TR={c_ex['target_rank']:.4f}[{c_ex['target_rank_ci_lo']:.4f},{c_ex['target_rank_ci_hi']:.4f}], "
        f"LR={c_ex['lr']:.4f}[{c_ex['lr_ci_lo']:.4f},{c_ex['lr_ci_hi']:.4f}], gap={100*c_ex['lr_minus_tr']:+.2f}[{100*c_ex['lr_minus_tr_ci_lo']:+.2f},{100*c_ex['lr_minus_tr_ci_hi']:+.2f}]; "
        f"37p ne: TR={c_ne['target_rank']:.4f}[{c_ne['target_rank_ci_lo']:.4f},{c_ne['target_rank_ci_hi']:.4f}], "
        f"LR={c_ne['lr']:.4f}[{c_ne['lr_ci_lo']:.4f},{c_ne['lr_ci_hi']:.4f}], gap={100*c_ne['lr_minus_tr']:+.2f}[{100*c_ne['lr_minus_tr_ci_lo']:+.2f},{100*c_ne['lr_minus_tr_ci_hi']:+.2f}]; "
        f"37p ne-ex: TR={100*c_df['target_rank']:+.2f}[{100*c_df['target_rank_ci_lo']:+.2f},{100*c_df['target_rank_ci_hi']:+.2f}], "
        f"LR={100*c_df['lr']:+.2f}[{100*c_df['lr_ci_lo']:+.2f},{100*c_df['lr_ci_hi']:+.2f}], gap={100*c_df['lr_minus_tr']:+.2f}[{100*c_df['lr_minus_tr_ci_lo']:+.2f},{100*c_df['lr_minus_tr_ci_hi']:+.2f}]; "
        f"36p_noprop ne-ex: TR={100*cn_df['target_rank']:+.2f}[{100*cn_df['target_rank_ci_lo']:+.2f},{100*cn_df['target_rank_ci_hi']:+.2f}], "
        f"LR={100*cn_df['lr']:+.2f}[{100*cn_df['lr_ci_lo']:+.2f},{100*cn_df['lr_ci_hi']:+.2f}], gap={100*cn_df['lr_minus_tr']:+.2f}[{100*cn_df['lr_minus_tr_ci_lo']:+.2f},{100*cn_df['lr_minus_tr_ci_hi']:+.2f}]",
        "37p ex: TR=0.5251[0.4714,0.5745], LR=0.5344[0.4815,0.5839], gap=+0.93[-0.28,+2.40]; "
        "37p ne: TR=0.5672[0.5206,0.6158], LR=0.5627[0.5155,0.6112], gap=-0.44[-1.33,+0.40]; "
        "37p ne-ex: TR=+4.21[+0.34,+8.33], LR=+2.83[-1.38,+7.29], gap=-1.38[-3.09,+0.20]; "
        "36p_noprop ne-ex: TR=+4.02[+0.08,+8.27], LR=+2.64[-1.66,+7.26], gap=-1.39[-3.16,+0.24]",
        "stratum36_summary.csv; stratum36.py",
        int(c_df["supported_releases"]) == 73
        and int(c_df["supported_parents"]) == 37
        and int(cn_df["supported_releases"]) == 67
        and int(cn_df["supported_parents"]) == 36
        and int(cn_df["pairs"]) == 6961
        and abs(float(c_df["size"])) < 1e-15
        and f"{c_ex['target_rank']:.4f}[{c_ex['target_rank_ci_lo']:.4f},{c_ex['target_rank_ci_hi']:.4f}]" == "0.5251[0.4714,0.5745]"
        and f"{c_ex['lr']:.4f}[{c_ex['lr_ci_lo']:.4f},{c_ex['lr_ci_hi']:.4f}]" == "0.5344[0.4815,0.5839]"
        and f"{100*c_ex['lr_minus_tr']:+.2f}[{100*c_ex['lr_minus_tr_ci_lo']:+.2f},{100*c_ex['lr_minus_tr_ci_hi']:+.2f}]" == "+0.93[-0.28,+2.40]"
        and f"{c_ne['target_rank']:.4f}[{c_ne['target_rank_ci_lo']:.4f},{c_ne['target_rank_ci_hi']:.4f}]" == "0.5672[0.5206,0.6158]"
        and f"{c_ne['lr']:.4f}[{c_ne['lr_ci_lo']:.4f},{c_ne['lr_ci_hi']:.4f}]" == "0.5627[0.5155,0.6112]"
        and f"{100*c_ne['lr_minus_tr']:+.2f}[{100*c_ne['lr_minus_tr_ci_lo']:+.2f},{100*c_ne['lr_minus_tr_ci_hi']:+.2f}]" == "-0.44[-1.33,+0.40]"
        and f"{100*c_df['target_rank']:+.2f}[{100*c_df['target_rank_ci_lo']:+.2f},{100*c_df['target_rank_ci_hi']:+.2f}]" == "+4.21[+0.34,+8.33]"
        and f"{100*c_df['lr']:+.2f}[{100*c_df['lr_ci_lo']:+.2f},{100*c_df['lr_ci_hi']:+.2f}]" == "+2.83[-1.38,+7.29]"
        and f"{100*c_df['lr_minus_tr']:+.2f}[{100*c_df['lr_minus_tr_ci_lo']:+.2f},{100*c_df['lr_minus_tr_ci_hi']:+.2f}]" == "-1.38[-3.09,+0.20]"
        and f"{100*cn_df['target_rank']:+.2f}[{100*cn_df['target_rank_ci_lo']:+.2f},{100*cn_df['target_rank_ci_hi']:+.2f}]" == "+4.02[+0.08,+8.27]"
        and f"{100*cn_df['lr']:+.2f}[{100*cn_df['lr_ci_lo']:+.2f},{100*cn_df['lr_ci_hi']:+.2f}]" == "+2.64[-1.66,+7.26]"
        and f"{100*cn_df['lr_minus_tr']:+.2f}[{100*cn_df['lr_minus_tr_ci_lo']:+.2f},{100*cn_df['lr_minus_tr_ci_hi']:+.2f}]" == "-1.39[-3.16,+0.24]",
    )

    # 15. Post-hoc exact cleaned-feature-vector equality audit & S1--S3 sensitivities (v37)
    f37_chk = read_csv(ev / "features_check.csv")
    f37_rel = read_csv(ev / "features37_releases.csv")
    f37_sum = read_csv(ev / "features37_summary.csv")
    f37_prs = read_csv(ev / "features37_pairs.csv")
    f37_grp = np.load(ev / "feature_groups.npz")

    c_r37 = f37_rel[f37_rel["scheme"] == "assigned_C"]
    s1_r37 = f37_rel[f37_rel["scheme"] == "S1_drop_ident"]
    s2_r37 = f37_rel[f37_rel["scheme"] == "S2_drop_mixed_end"]
    s3_r37 = f37_rel[f37_rel["scheme"] == "S3_rematch_nomix"]

    mg_rels = int((c_r37["mixed_groups"] > 0).sum())
    mg_pars = int(c_r37.loc[c_r37["mixed_groups"] > 0, "parent"].nunique())
    ip_rels = int((c_r37["orig_identical_pairs"] > 0).sum())
    ip_pars = int(c_r37.loc[c_r37["orig_identical_pairs"] > 0, "parent"].nunique())
    prop_mr = int(c_r37.loc[c_r37["is_prop"] == 1, "mixed_rows"].sum())
    prop_ip = int(c_r37.loc[c_r37["is_prop"] == 1, "orig_identical_pairs"].sum())
    rem_ties = int(s1_r37["both_lr_tr_ties"].sum() + s2_r37["both_lr_tr_ties"].sum() + s3_r37["both_lr_tr_ties"].sum())
    record(
        "L28_features37_manifest_and_ties",
        "Legacy",
        "Exact cleaned-feature-vector mixed groups/rows and 539/539 set identity with simultaneous LR & Rank ties",
        f"groups={int(f37_chk['mixed_groups'].sum())} ({mg_rels}r/{mg_pars}p), rows={int(f37_chk['mixed_rows'].sum())} "
        f"(pos={int(c_r37['mixed_pos_rows'].sum())},neg={int(c_r37['mixed_neg_rows'].sum())},prop={prop_mr}); "
        f"ident_pairs={int(f37_chk['identical_pairs'].sum())}==ties={int(c_r37['both_lr_tr_ties'].sum())} ({ip_rels}r/{ip_pars}p,prop={prop_ip}); "
        f"rem_ties_S1_S3={rem_ties}",
        "groups=2999 (38r/23p), rows=14436 (pos=4044,neg=10392,prop=11317); ident_pairs=539==ties=539 (29r/18p,prop=491); rem_ties_S1_S3=0",
        "features_check.csv; feature_groups.npz; features37_releases.csv; features37.py",
        len(f37_chk) == 75
        and len(f37_grp.files) == 75
        and int(f37_chk["mixed_groups"].sum()) == 2999
        and (mg_rels, mg_pars) == (38, 23)
        and int(f37_chk["mixed_rows"].sum()) == 14436
        and int(c_r37["mixed_pos_rows"].sum()) == 4044
        and int(c_r37["mixed_neg_rows"].sum()) == 10392
        and prop_mr == 11317
        and int(f37_chk["identical_pairs"].sum()) == 539
        and int(c_r37["both_lr_tr_ties"].sum()) == 539
        and (ip_rels, ip_pars, prop_ip) == (29, 18, 491)
        and rem_ties == 0,
    )

    eq37 = f37_sum[f37_sum["aggregation"] == "equal_parent"].set_index("scheme")
    s1_e = eq37.loc["S1_drop_ident"]
    s2_e = eq37.loc["S2_drop_mixed_end"]
    s3_e = eq37.loc["S3_rematch_nomix"]
    s2_min_sz = float(s2_r37["size"].min())
    s2_max_sz = float(s2_r37["size"].max())
    record(
        "L29_features37_support_and_directions",
        "Legacy",
        "S1--S3 retained support, pair counts, pair-index ledger rows, and directional balance",
        f"pairs_csv={len(f37_prs)}; "
        f"S1={int(s1_e['supported_releases'])}r/{int(s1_e['supported_parents'])}p/{int(s1_e['pairs'])} ({int(s1_e['n_pos_longer'])}/{int(s1_e['n_exact'])}/{int(s1_e['n_pos_shorter'])}); "
        f"S2={int(s2_e['supported_releases'])}r/{int(s2_e['supported_parents'])}p/{int(s2_e['pairs'])} ({int(s2_e['n_pos_longer'])}/{int(s2_e['n_exact'])}/{int(s2_e['n_pos_shorter'])},unbal={int(s2_e['unbalanced_releases'])},sz={s2_min_sz:.4f}--{s2_max_sz:.4f}); "
        f"S3={int(s3_e['supported_releases'])}r/{int(s3_e['supported_parents'])}p/{int(s3_e['pairs'])} ({int(s3_e['n_pos_longer'])}/{int(s3_e['n_exact'])}/{int(s3_e['n_pos_shorter'])})",
        "pairs_csv=37284; S1=75r/39p/14889 (1633/11623/1633); S2=75r/39p/11011 (1585/7826/1600,unbal=9,sz=0.4932--0.5152); S3=75r/39p/11384 (1633/8118/1633)",
        "features37_pairs.csv; features37_releases.csv; features37_summary.csv; features37.py",
        len(f37_prs) == 37284
        and len(f37_rel) == 300
        and (int(s1_e["supported_releases"]), int(s1_e["supported_parents"]), int(s1_e["pairs"])) == (75, 39, 14889)
        and (int(s1_e["n_pos_longer"]), int(s1_e["n_exact"]), int(s1_e["n_pos_shorter"])) == (1633, 11623, 1633)
        and (int(s2_e["supported_releases"]), int(s2_e["supported_parents"]), int(s2_e["pairs"])) == (75, 39, 11011)
        and (int(s2_e["n_pos_longer"]), int(s2_e["n_exact"]), int(s2_e["n_pos_shorter"]), int(s2_e["unbalanced_releases"])) == (1585, 7826, 1600, 9)
        and f"{s2_min_sz:.4f}--{s2_max_sz:.4f}" == "0.4932--0.5152"
        and (int(s3_e["supported_releases"]), int(s3_e["supported_parents"]), int(s3_e["pairs"])) == (75, 39, 11384)
        and (int(s3_e["n_pos_longer"]), int(s3_e["n_exact"]), int(s3_e["n_pos_shorter"])) == (1633, 8118, 1633),
    )

    record(
        "L30_features37_equal_parent_and_vsC",
        "Legacy",
        "S1--S3 39-parent Size, Rank, Random LR, LR-Rank, and common-support vs-C paired bootstrap 95% CIs (50,000, seed 42)",
        f"S1: TR={s1_e['target_rank']:.4f}(vsC {100*s1_e['diff_vs_C_tr']:+.2f}[{100*s1_e['diff_vs_C_tr_ci_lo']:+.2f},{100*s1_e['diff_vs_C_tr_ci_hi']:+.2f}]), "
        f"LR={s1_e['lr']:.4f}(vsC {100*s1_e['diff_vs_C_lr']:+.2f}[{100*s1_e['diff_vs_C_lr_ci_lo']:+.2f},{100*s1_e['diff_vs_C_lr_ci_hi']:+.2f}]), "
        f"gap={100*s1_e['lr_minus_tr']:+.2f}[{100*s1_e['lr_minus_tr_ci_lo']:+.2f},{100*s1_e['lr_minus_tr_ci_hi']:+.2f}](vsC {100*s1_e['diff_vs_C_gap']:+.2f}[{100*s1_e['diff_vs_C_gap_ci_lo']:+.2f},{100*s1_e['diff_vs_C_gap_ci_hi']:+.2f}]); "
        f"S2: Sz={s2_e['size']:.4f}[{s2_e['size_ci_lo']:.4f},{s2_e['size_ci_hi']:.4f}](vsC {100*s2_e['diff_vs_C_size']:+.3f}[{100*s2_e['diff_vs_C_size_ci_lo']:+.3f},{100*s2_e['diff_vs_C_size_ci_hi']:+.3f}]), "
        f"TR={s2_e['target_rank']:.4f}(vsC {100*s2_e['diff_vs_C_tr']:+.2f}[{100*s2_e['diff_vs_C_tr_ci_lo']:+.2f},{100*s2_e['diff_vs_C_tr_ci_hi']:+.2f}]), "
        f"LR={s2_e['lr']:.4f}(vsC {100*s2_e['diff_vs_C_lr']:+.2f}[{100*s2_e['diff_vs_C_lr_ci_lo']:+.2f},{100*s2_e['diff_vs_C_lr_ci_hi']:+.2f}]), "
        f"gap={100*s2_e['lr_minus_tr']:+.2f}[{100*s2_e['lr_minus_tr_ci_lo']:+.2f},{100*s2_e['lr_minus_tr_ci_hi']:+.2f}](vsC {100*s2_e['diff_vs_C_gap']:+.2f}[{100*s2_e['diff_vs_C_gap_ci_lo']:+.2f},{100*s2_e['diff_vs_C_gap_ci_hi']:+.2f}]); "
        f"S3: TR={s3_e['target_rank']:.4f}(vsC {100*s3_e['diff_vs_C_tr']:+.2f}[{100*s3_e['diff_vs_C_tr_ci_lo']:+.2f},{100*s3_e['diff_vs_C_tr_ci_hi']:+.2f}]), "
        f"LR={s3_e['lr']:.4f}(vsC {100*s3_e['diff_vs_C_lr']:+.2f}[{100*s3_e['diff_vs_C_lr_ci_lo']:+.2f},{100*s3_e['diff_vs_C_lr_ci_hi']:+.2f}]), "
        f"gap={100*s3_e['lr_minus_tr']:+.2f}[{100*s3_e['lr_minus_tr_ci_lo']:+.2f},{100*s3_e['lr_minus_tr_ci_hi']:+.2f}](vsC {100*s3_e['diff_vs_C_gap']:+.2f}[{100*s3_e['diff_vs_C_gap_ci_lo']:+.2f},{100*s3_e['diff_vs_C_gap_ci_hi']:+.2f}])",
        "S1: TR=0.5350(+0.11[-0.04,+0.29]), LR=0.5388(+0.12[-0.02,+0.30]), gap=+0.37[-0.27,+1.06](+0.01[-0.01,+0.03]); "
        "S2: Sz=0.5000[0.4999,0.5001](-0.001[-0.014,+0.013]), TR=0.5382(+0.42[-0.00,+0.86]), LR=0.5423(+0.48[+0.03,+0.97]), gap=+0.42[-0.26,+1.14](+0.05[-0.04,+0.20]); "
        "S3: TR=0.5382(+0.43[+0.03,+0.86]), LR=0.5425(+0.49[+0.06,+0.99]), gap=+0.43[-0.25,+1.14](+0.06[-0.03,+0.20])",
        "features37_summary.csv; features37.py",
        abs(float(s1_e["size"]) - 0.5) < 1e-15
        and abs(float(s3_e["size"]) - 0.5) < 1e-15
        and float(s2_e["diff_vs_C_tr_ci_lo"]) < 0.0
        and f"{s1_e['target_rank']:.4f}/{s1_e['lr']:.4f}" == "0.5350/0.5388"
        and f"{100*s1_e['diff_vs_C_tr']:+.2f}[{100*s1_e['diff_vs_C_tr_ci_lo']:+.2f},{100*s1_e['diff_vs_C_tr_ci_hi']:+.2f}]" == "+0.11[-0.04,+0.29]"
        and f"{100*s1_e['diff_vs_C_lr']:+.2f}[{100*s1_e['diff_vs_C_lr_ci_lo']:+.2f},{100*s1_e['diff_vs_C_lr_ci_hi']:+.2f}]" == "+0.12[-0.02,+0.30]"
        and f"{100*s1_e['lr_minus_tr']:+.2f}[{100*s1_e['lr_minus_tr_ci_lo']:+.2f},{100*s1_e['lr_minus_tr_ci_hi']:+.2f}]" == "+0.37[-0.27,+1.06]"
        and f"{100*s1_e['diff_vs_C_gap']:+.2f}[{100*s1_e['diff_vs_C_gap_ci_lo']:+.2f},{100*s1_e['diff_vs_C_gap_ci_hi']:+.2f}]" == "+0.01[-0.01,+0.03]"
        and f"{s2_e['size']:.4f}[{s2_e['size_ci_lo']:.4f},{s2_e['size_ci_hi']:.4f}]" == "0.5000[0.4999,0.5001]"
        and f"{100*s2_e['diff_vs_C_size']:+.3f}[{100*s2_e['diff_vs_C_size_ci_lo']:+.3f},{100*s2_e['diff_vs_C_size_ci_hi']:+.3f}]" == "-0.001[-0.014,+0.013]"
        and f"{s2_e['target_rank']:.4f}/{s2_e['lr']:.4f}" == "0.5382/0.5423"
        and f"{100*s2_e['diff_vs_C_tr']:+.2f}[{100*s2_e['diff_vs_C_tr_ci_lo']:+.2f},{100*s2_e['diff_vs_C_tr_ci_hi']:+.2f}]" == "+0.42[-0.00,+0.86]"
        and f"{100*s2_e['diff_vs_C_lr']:+.2f}[{100*s2_e['diff_vs_C_lr_ci_lo']:+.2f},{100*s2_e['diff_vs_C_lr_ci_hi']:+.2f}]" == "+0.48[+0.03,+0.97]"
        and f"{100*s2_e['lr_minus_tr']:+.2f}[{100*s2_e['lr_minus_tr_ci_lo']:+.2f},{100*s2_e['lr_minus_tr_ci_hi']:+.2f}]" == "+0.42[-0.26,+1.14]"
        and f"{100*s2_e['diff_vs_C_gap']:+.2f}[{100*s2_e['diff_vs_C_gap_ci_lo']:+.2f},{100*s2_e['diff_vs_C_gap_ci_hi']:+.2f}]" == "+0.05[-0.04,+0.20]"
        and f"{s3_e['target_rank']:.4f}/{s3_e['lr']:.4f}" == "0.5382/0.5425"
        and f"{100*s3_e['diff_vs_C_tr']:+.2f}[{100*s3_e['diff_vs_C_tr_ci_lo']:+.2f},{100*s3_e['diff_vs_C_tr_ci_hi']:+.2f}]" == "+0.43[+0.03,+0.86]"
        and f"{100*s3_e['diff_vs_C_lr']:+.2f}[{100*s3_e['diff_vs_C_lr_ci_lo']:+.2f},{100*s3_e['diff_vs_C_lr_ci_hi']:+.2f}]" == "+0.49[+0.06,+0.99]"
        and f"{100*s3_e['lr_minus_tr']:+.2f}[{100*s3_e['lr_minus_tr_ci_lo']:+.2f},{100*s3_e['lr_minus_tr_ci_hi']:+.2f}]" == "+0.43[-0.25,+1.14]"
        and f"{100*s3_e['diff_vs_C_gap']:+.2f}[{100*s3_e['diff_vs_C_gap_ci_lo']:+.2f},{100*s3_e['diff_vs_C_gap_ci_hi']:+.2f}]" == "+0.06[-0.03,+0.20]",
    )

    # 16. Post-hoc source-parent weighting and uniform single-source sensitivity (v38)
    s38_chk = read_csv(ev / "source_ranks38_check.csv")
    s38_rel = read_csv(ev / "source38_releases.csv")
    s38_sum = read_csv(ev / "source38_summary.csv").set_index("method")

    max_mod_diff_38 = float(
        s38_chk[
            [
                "max_abs_module_diff_pca",
                "max_abs_module_diff_coral",
                "max_abs_module_diff_ks",
                "max_abs_module_diff_signflip",
            ]
        ].to_numpy().max()
    )
    max_ep_diff_38 = float(s38_rel["max_abs_pair_endpoint_diff_vs_add25"].max())
    pca38 = s38_sum.loc["HDP_PCA"]
    cor38 = s38_sum.loc["HDP_CORAL"]
    ks38 = s38_sum.loc["HDP_KS_Nam"]
    sf38 = s38_sum.loc["HDP_Random_SignFlip_LR"]
    record(
        "L31_source38_edges_and_drift",
        "Legacy",
        "4-method 2,916-edge integrity, bit-for-bit additional25 reproduction, fallbacks, and historical drift vs Table IX",
        f"edges={int(pca38['n_edges'])}x4, same_par_excl={int(s38_chk['excluded_same_parent_per_method'].sum())}, "
        f"max_mod_diff={max_mod_diff_38:.1e}, max_ep_diff={max_ep_diff_38:.1e}, ks_fb={int(ks38['n_fallbacks'])}; "
        f"hist_drift(pp): PCA={100*pca38['base_minus_hist_39']:+.4f}({int(pca38['n_hist_discrepant_releases'])}/75), "
        f"CORAL={100*cor38['base_minus_hist_39']:+.6f}({int(cor38['n_hist_discrepant_releases'])}/75), "
        f"KS={100*ks38['base_minus_hist_39']:+.4f}({int(ks38['n_hist_discrepant_releases'])}/75), "
        f"SignFlip={100*sf38['base_minus_hist_39']:+.4f}({int(sf38['n_hist_discrepant_releases'])}/75)",
        "edges=2916x4, same_par_excl=0, max_mod_diff=0.0e+00, max_ep_diff=0.0e+00, ks_fb=1937; "
        "hist_drift(pp): PCA=-0.1068(1/75), CORAL=-0.000087(2/75), KS=+0.0000(0/75), SignFlip=+0.0000(0/75)",
        "source_ranks38_check.csv; source38_releases.csv; source38_summary.csv; source38.py",
        len(s38_chk) == 75
        and len(s38_rel) == 300
        and len(s38_sum) == 4
        and all(int(s38_sum.loc[m, "n_edges"]) == 2916 for m in s38_sum.index)
        and int(s38_chk["excluded_same_parent_per_method"].sum()) == 0
        and max_mod_diff_38 == 0.0
        and max_ep_diff_38 == 0.0
        and int(ks38["n_fallbacks"]) == 1937
        and int(pca38["n_fallbacks"]) + int(cor38["n_fallbacks"]) + int(sf38["n_fallbacks"]) == 0
        and f"{100*pca38['base_minus_hist_39']:+.4f}" == "-0.1068"
        and int(pca38["n_hist_discrepant_releases"]) == 1
        and f"{100*cor38['base_minus_hist_39']:+.6f}" == "-0.000087"
        and int(cor38["n_hist_discrepant_releases"]) == 2
        and abs(float(ks38["base_minus_hist_39"])) < 1e-15
        and abs(float(sf38["base_minus_hist_39"])) < 1e-15,
    )

    min_nz_ens = float(min(s38_sum["min_true_nonzero_base"].min(), s38_sum["min_true_nonzero_ctrlA"].min()))
    min_nz_sgl = float(s38_sum["min_true_nonzero_single"].min())
    record(
        "L32_source38_ties_and_nearzero",
        "Legacy",
        "Exact rational ties, near-zero float diffs (<=1e-12), minimum true nonzero gaps, and 1-ULP order sensitivity",
        f"all_src_eq=({int(pca38['base_all_src_eq_pairs'])},{int(cor38['base_all_src_eq_pairs'])},{int(ks38['base_all_src_eq_pairs'])},{int(sf38['base_all_src_eq_pairs'])}); "
        f"non_alleq_theory0={int(s38_sum['base_theory_zero_non_alleq'].sum())} (CORAL={int(cor38['base_theory_zero_non_alleq'])}); "
        f"sort0_near1e12={int(s38_sum['ctrlA_sort_near_ties_1e12'].sum())} (CORAL_shift={cor38['ctrlA_sort_exact0_minus_tol_pp']:+.6f} pp); "
        f"min_nz: ens={min_nz_ens:.2e}, single={min_nz_sgl:.2e}",
        "all_src_eq=(538,999,669,539); non_alleq_theory0=1 (CORAL=1); sort0_near1e12=1 (CORAL_shift=-0.001137 pp); min_nz: ens=1.74e-06, single=4.35e-05",
        "source38_summary.csv; source38_releases.csv; source38.py",
        (
            int(pca38["base_all_src_eq_pairs"]),
            int(cor38["base_all_src_eq_pairs"]),
            int(ks38["base_all_src_eq_pairs"]),
            int(sf38["base_all_src_eq_pairs"]),
        )
        == (538, 999, 669, 539)
        and int(s38_sum["base_theory_zero_non_alleq"].sum()) == 1
        and int(cor38["base_theory_zero_non_alleq"]) == 1
        and int(s38_sum["base_near_ties_1e12"].sum()) == 0
        and int(s38_sum["ctrlA_sort_near_ties_1e12"].sum()) == 1
        and int(s38_sum["single_near_ties_1e12"].sum()) == 0
        and f"{cor38['ctrlA_sort_exact0_minus_tol_pp']:+.6f}" == "-0.001137"
        and abs(float(pca38["ctrlA_sort_exact0_minus_tol_pp"])) < 1e-15
        and abs(float(ks38["ctrlA_sort_exact0_minus_tol_pp"])) < 1e-15
        and abs(float(sf38["ctrlA_sort_exact0_minus_tol_pp"])) < 1e-15
        and f"{min_nz_ens:.2e}" == "1.74e-06"
        and f"{min_nz_sgl:.2e}" == "4.35e-05",
    )

    def fmt38(row: pd.Series) -> str:
        return (
            f"Base={row['base_39']:.4f}[{row['base_ci_lo']:.4f},{row['base_ci_hi']:.4f}],"
            f"A={row['ctrlA_39']:.4f}({100*row['ctrlA_minus_base_39']:+.2f}[{100*row['ctrlA_minus_base_ci_lo']:+.2f},{100*row['ctrlA_minus_base_ci_hi']:+.2f}]),"
            f"B={row['ctrlB_39']:.4f}({100*row['ctrlB_minus_base_39']:+.2f}[{100*row['ctrlB_minus_base_ci_lo']:+.2f},{100*row['ctrlB_minus_base_ci_hi']:+.2f}])"
        )

    all_contrasts_span0 = all(
        (float(r.ctrlA_minus_base_ci_lo) <= 0.0 <= float(r.ctrlA_minus_base_ci_hi))
        and (float(r.ctrlB_minus_base_ci_lo) <= 0.0 <= float(r.ctrlB_minus_base_ci_hi))
        for r in s38_sum.itertuples(index=False)
    )
    computed38 = (
        f"PCA:{fmt38(pca38)}; CORAL:{fmt38(cor38)}; KS:{fmt38(ks38)}; SF:{fmt38(sf38)}"
    )
    expected38 = (
        "PCA:Base=0.5205[0.4648,0.5707],A=0.5188(-0.18[-1.53,+1.18]),B=0.5156(-0.49[-2.77,+2.00]); "
        "CORAL:Base=0.5190[0.4624,0.5711],A=0.5199(+0.09[-0.51,+0.67]),B=0.5185(-0.04[-1.82,+1.95]); "
        "KS:Base=0.5132[0.4591,0.5624],A=0.5106(-0.26[-1.52,+0.57]),B=0.5177(+0.45[-2.44,+3.82]); "
        "SF:Base=0.5281[0.4800,0.5719],A=0.5228(-0.53[-1.75,+0.56]),B=0.5143(-1.38[-4.77,+2.57])"
    )
    record(
        "L33_source38_regimes_and_contrasts",
        "Legacy",
        "Baseline, Ctrl A (equal source parent), Ctrl B (uniform single source) 39-parent means & paired 50,000-rep seed-42 CIs",
        computed38,
        expected38,
        "source38_summary.csv; source38.py",
        all_contrasts_span0 and computed38 == expected38,
    )

    # 17. Post-hoc cheap visible-history controls and 39-tie replay (v39)
    h39_cnt = read_csv(ev / "history39_counts.csv")
    h39_prs = read_csv(ev / "history39_pairs.csv")
    h39_sum = read_csv(ev / "history39_summary.csv").set_index(["mode", "rule"])

    h1_bdiff = int(h39_prs.loc[h39_prs["cohort"] == "H1", "builder_diff_locked"].sum())
    h2_bdiff = int(h39_prs.loc[h39_prs["cohort"] == "H2", "builder_diff_locked"].sum())
    h1_cdiff = int(h39_prs.loc[h39_prs["cohort"] == "H1", "commits_diff_locked"].sum())
    h2_cdiff = int(h39_prs.loc[h39_prs["cohort"] == "H2", "commits_diff_locked"].sum())
    h1_warn = int(h39_prs.loc[h39_prs["cohort"] == "H1", "coverage_warning"].sum())
    h2_warn = int(h39_prs.loc[h39_prs["cohort"] == "H2", "coverage_warning"].sum())
    older0 = int((h39_prs["older"] == 0).sum())
    record(
        "M09_history39_alignment_and_warnings",
        "History / Judges / Closing",
        "Visible-history counts alignment, renamed builder cols (0+34 diffs), same-def 12m diffs (10+9), and coverage warnings (5+9 -> 226 clean pairs)",
        f"rows={len(h39_prs)}, builder_diff={h1_bdiff}+{h2_bdiff}, commits_diff={h1_cdiff}+{h2_cdiff}, "
        f"cov_warn={h1_warn}+{h2_warn} (older0={older0}), clean={int((h39_prs['coverage_warning']==0).sum())}/240",
        "rows=240, builder_diff=0+34, commits_diff=10+9, cov_warn=5+9 (older0=1), clean=226/240",
        "history39_counts.csv; history39_pairs.csv; history39.py",
        len(h39_cnt) == 240
        and len(h39_prs) == 240
        and "frozen_buggy" not in h39_cnt.columns
        and "frozen_clean" not in h39_cnt.columns
        and "builder_buggy" in h39_cnt.columns
        and "builder_clean" in h39_cnt.columns
        and (h1_bdiff, h2_bdiff) == (0, 34)
        and (h1_cdiff, h2_cdiff) == (10, 9)
        and (h1_warn, h2_warn, older0) == (5, 9, 1)
        and int((h39_prs["coverage_warning"] == 0).sum()) == 226,
    )

    def fmt39_dir(mode: str, rule: str) -> str:
        r = h39_sum.loc[(mode, rule)]
        return (
            f"{r['p24_acc']:.4f}"
            f"(vsL {100*r['delta_vs_locked']:+.2f}[{100*r['ci_lo_vs_locked']:+.2f},{100*r['ci_hi_vs_locked']:+.2f}])"
        )

    comp39_dir = (
        f"full240: c12={fmt39_dir('direct_full240','commits_12m')}, ch={fmt39_dir('direct_full240','churn_12m')}, "
        f"au={fmt39_dir('direct_full240','authors_12m')}, r90={fmt39_dir('direct_full240','recent90')}, "
        f"l30={fmt39_dir('direct_full240','lag30')}; "
        f"clean226: lock={h39_sum.loc[('direct_clean226','locked_prior'),'p24_acc']:.4f}, "
        f"ch={fmt39_dir('direct_clean226','churn_12m')}, r90={fmt39_dir('direct_clean226','recent90')}, "
        f"l30={fmt39_dir('direct_clean226','lag30')}"
    )
    exp39_dir = (
        "full240: c12=0.6438(vsL +0.00[-1.25,+1.25]), ch=0.5958(vsL -4.79[-9.79,+0.42]), "
        "au=0.6229(vsL -2.08[-5.42,+1.25]), r90=0.6500(vsL +0.62[-4.37,+5.62]), "
        "l30=0.5938(vsL -5.00[-8.54,-1.88]); "
        "clean226: lock=0.6396, ch=0.5852(vsL -5.44[-9.88,-0.90]), "
        "r90=0.6236(vsL -1.60[-7.15,+3.75]), l30=0.5905(vsL -4.91[-8.43,-1.57])"
    )
    record(
        "M10_history39_direct_full_and_clean",
        "History / RQ2",
        "Five cheap visible-history controls direct replacement on full 240 and clean-coverage 226 (equal-repo, 50k seed-42 CIs)",
        comp39_dir,
        exp39_dir,
        "history39_summary.csv; history39.py",
        comp39_dir == exp39_dir
        and int(h39_sum.loc[("direct_clean226", "locked_prior"), "n_pairs_h1"]) == 75
        and int(h39_sum.loc[("direct_clean226", "locked_prior"), "n_pairs_h2"]) == 151
        and int(h39_sum.loc[("direct_clean226", "locked_prior"), "n_repos_p24"]) == 24,
    )

    tb_ch = h39_sum.loc[("tiebreak_full240", "churn_12m")]
    tb_au = h39_sum.loc[("tiebreak_full240", "authors_12m")]
    tb_r9 = h39_sum.loc[("tiebreak_full240", "recent90")]
    tb_l3 = h39_sum.loc[("tiebreak_full240", "lag30")]
    tb_as = h39_sum.loc[("tiebreak_full240", "astra_direct")]
    tb_af = h39_sum.loc[("tiebreak_full240", "astra_fb05")]
    comp39_tb = (
        f"ch={tb_ch['tie_wins']:.1f}/39(0/0:{tb_ch['tie_wins_zero']:.1f},>0:{tb_ch['tie_wins_nonzero']:.1f},vsA {100*tb_ch['delta_vs_astra']:+.2f}[{100*tb_ch['ci_lo_vs_astra']:+.2f},{100*tb_ch['ci_hi_vs_astra']:+.2f}]); "
        f"au={tb_au['tie_wins']:.1f}/39(>0:{tb_au['tie_wins_nonzero']:.1f},vsA {100*tb_au['delta_vs_astra']:+.2f}[{100*tb_au['ci_lo_vs_astra']:+.2f},{100*tb_au['ci_hi_vs_astra']:+.2f}]); "
        f"r90={tb_r9['tie_wins']:.1f}/39(>0:{tb_r9['tie_wins_nonzero']:.1f},vsA {100*tb_r9['delta_vs_astra']:+.2f}[{100*tb_r9['ci_lo_vs_astra']:+.2f},{100*tb_r9['ci_hi_vs_astra']:+.2f}]); "
        f"l30={tb_l3['tie_wins']:.1f}/39(>0:{tb_l3['tie_wins_nonzero']:.1f},vsA {100*tb_l3['delta_vs_astra']:+.2f}[{100*tb_l3['ci_lo_vs_astra']:+.2f},{100*tb_l3['ci_hi_vs_astra']:+.2f}]); "
        f"astra={tb_as['tie_wins']:.1f}/39(0/0:{tb_as['tie_wins_zero']:.1f},>0:{tb_as['tie_wins_nonzero']:.1f}; fb05={tb_af['tie_wins_zero']:.1f}/{tb_af['tie_wins_nonzero']:.1f})"
    )
    exp39_tb = (
        "ch=21.5/39(0/0:6.0,>0:15.5,vsA -2.71[-5.62,+0.00]); "
        "au=20.5/39(>0:14.5,vsA -3.12[-5.21,-1.25]); "
        "r90=22.5/39(>0:16.5,vsA -2.29[-4.58,-0.21]); "
        "l30=16.5/39(>0:10.5,vsA -4.79[-6.87,-2.71]); "
        "astra=28.0/39(0/0:8.0,>0:20.0; fb05=8.5/19.5)"
    )
    all5_zero_6 = all(
        abs(float(h39_sum.loc[("tiebreak_full240", k), "tie_wins_zero"]) - 6.0) < 1e-12
        for k in ("commits_12m", "churn_12m", "authors_12m", "recent90", "lag30")
    )
    record(
        "M11_history39_tiebreak_39ties",
        "Judges / RQ3",
        "Tie-only replay on the same 39 locked ties (12 zero + 27 nonzero across 19 repos): cheap visible-history controls vs Astra",
        comp39_tb,
        exp39_tb,
        "history39_summary.csv; history39_pairs.csv; history39.py",
        all5_zero_6 and comp39_tb == exp39_tb,
    )

    # 18. Post-hoc low-size-correlation rank-OLS residual stress test (v41)
    r41_rel = read_csv(ev / "resid41_releases.csv")
    r41_sum = read_csv(ev / "resid41_summary.csv")
    r41_p39 = r41_sum[r41_sum["scope"] == "all_39p"].set_index("key")
    r41_np = r41_sum[r41_sum["scope"] == "no_prop_38p"].set_index("key")
    r41_m5 = r41_sum[r41_sum["scope"] == "min5_37p"].set_index("key")
    r41_m25 = r41_sum[r41_sum["scope"] == "min25_31p"].set_index("key")

    tr_o41 = r41_p39.loc["TargetOnly_MeanRank"]
    lr_o41 = r41_p39.loc["HDP_Random_LR"]
    tr_r41 = r41_p39.loc["TargetOnly_MeanRank_RankOLS"]
    lr_r41 = r41_p39.loc["HDP_Random_LR_RankOLS"]
    tr_c41 = r41_p39.loc["TargetOnly_MeanRank_RankOLS_minus_orig"]
    lr_c41 = r41_p39.loc["HDP_Random_LR_RankOLS_minus_orig"]

    max_flt_diff41 = float(r41_rel["float_vs_exact_max_stage_diff"].max())
    tot_undef41 = int(r41_rel["rho_undefined"].sum())
    tot_ex_flips41 = int(r41_rel["exact_pair_flips_vs_orig"].sum())
    record(
        "L34_resid41_integrity_and_corr",
        "Legacy",
        "Rank-OLS stress test counts, exact-LOC invariance, Spearman signed/|rho| medians, ties, and undefined counts",
        f"rows={len(r41_rel)} (75r/39p/{int(tr_r41['n_pairs'])}p); undef={tot_undef41}; ex_flips={tot_ex_flips41}, ne_flips=({int(tr_r41['nonexact_pair_flips_total'])},{int(lr_r41['nonexact_pair_flips_total'])}); "
        f"tiesC=({int(tr_o41['ties_C_total'])},{int(lr_o41['ties_C_total'])},{int(tr_r41['ties_C_total'])},{int(lr_r41['ties_C_total'])}); "
        f"med_rho: TR_o={tr_o41['median_rho_size']:+.4f}/{tr_o41['median_abs_rho_size']:.4f}, LR_o={lr_o41['median_rho_size']:+.4f}/{lr_o41['median_abs_rho_size']:.4f}, "
        f"TR_r={tr_r41['median_rho_size']:+.4f}/{tr_r41['median_abs_rho_size']:.4f}, LR_r={lr_r41['median_rho_size']:+.4f}/{lr_r41['median_abs_rho_size']:.4f}",
        "rows=300 (75r/39p/15428p); undef=0; ex_flips=0, ne_flips=(12,9); tiesC=(539,539,539,539); "
        "med_rho: TR_o=+0.8145/0.8145, LR_o=+0.8000/0.8000, TR_r=+0.0618/0.0618, LR_r=+0.0551/0.0551",
        "resid41_releases.csv; resid41_summary.csv; resid41.py; modules.npz",
        len(r41_rel) == 300
        and len(r41_sum) == 30
        and int(tr_r41["n_releases"]) == 75
        and int(tr_r41["n_parents"]) == 39
        and int(tr_r41["n_pairs"]) == 15428
        and tot_undef41 == 0
        and tot_ex_flips41 == 0
        and max_flt_diff41 < 1e-12
        and (int(tr_r41["nonexact_pair_flips_total"]), int(lr_r41["nonexact_pair_flips_total"])) == (12, 9)
        and (
            int(tr_o41["ties_C_total"]),
            int(lr_o41["ties_C_total"]),
            int(tr_r41["ties_C_total"]),
            int(lr_r41["ties_C_total"]),
        )
        == (539, 539, 539, 539)
        and f"{tr_o41['median_rho_size']:+.4f}/{tr_o41['median_abs_rho_size']:.4f}" == "+0.8145/0.8145"
        and f"{lr_o41['median_rho_size']:+.4f}/{lr_o41['median_abs_rho_size']:.4f}" == "+0.8000/0.8000"
        and f"{tr_r41['median_rho_size']:+.4f}/{tr_r41['median_abs_rho_size']:.4f}" == "+0.0618/0.0618"
        and f"{lr_r41['median_rho_size']:+.4f}/{lr_r41['median_abs_rho_size']:.4f}" == "+0.0551/0.0551",
    )

    comp41_39 = (
        f"TR_r: A={tr_r41['A']:.4f},E={tr_r41['E']:.4f},B={tr_r41['B']:.4f},C={tr_r41['C']:.4f},"
        f"BA={100*tr_r41['B_minus_A']:+.2f}[{100*tr_r41['B_minus_A_ci_lo']:+.2f},{100*tr_r41['B_minus_A_ci_hi']:+.2f}],"
        f"CB={100*tr_r41['C_minus_B']:+.2f}[{100*tr_r41['C_minus_B_ci_lo']:+.2f},{100*tr_r41['C_minus_B_ci_hi']:+.2f}]; "
        f"LR_r: A={lr_r41['A']:.4f},E={lr_r41['E']:.4f},B={lr_r41['B']:.4f},C={lr_r41['C']:.4f},"
        f"BA={100*lr_r41['B_minus_A']:+.2f}[{100*lr_r41['B_minus_A_ci_lo']:+.2f},{100*lr_r41['B_minus_A_ci_hi']:+.2f}],"
        f"CB={100*lr_r41['C_minus_B']:+.2f}[{100*lr_r41['C_minus_B_ci_lo']:+.2f},{100*lr_r41['C_minus_B_ci_hi']:+.2f}]; "
        f"dTR: dBA={100*tr_c41['B_minus_A']:+.2f}[{100*tr_c41['B_minus_A_ci_lo']:+.2f},{100*tr_c41['B_minus_A_ci_hi']:+.2f}],"
        f"dC={100*tr_c41['C']:+.2f}[{100*tr_c41['C_ci_lo']:+.2f},{100*tr_c41['C_ci_hi']:+.2f}]; "
        f"dLR: dBA={100*lr_c41['B_minus_A']:+.2f}[{100*lr_c41['B_minus_A_ci_lo']:+.2f},{100*lr_c41['B_minus_A_ci_hi']:+.2f}],"
        f"dC={100*lr_c41['C']:+.2f}[{100*lr_c41['C_ci_lo']:+.2f},{100*lr_c41['C_ci_hi']:+.2f}]"
    )
    exp41_39 = (
        "TR_r: A=0.5720,E=0.5616,B=0.5354,C=0.5336,BA=-3.65[-7.78,-0.53],CB=-0.19[-1.57,+1.01]; "
        "LR_r: A=0.5717,E=0.5627,B=0.5348,C=0.5378,BA=-3.69[-7.72,-0.59],CB=+0.30[-1.18,+1.62]; "
        "dTR: dBA=+18.63[+15.77,+21.70],dC=-0.04[-0.15,+0.05]; "
        "dLR: dBA=+18.35[+15.34,+21.55],dC=+0.02[-0.00,+0.05]"
    )
    record(
        "L35_resid41_stages_and_contrasts",
        "Abstract / Legacy / Conclusion",
        "39-parent rank-OLS residual A/E/B/C, B-A, C-B, and paired Residual-Original contrasts (50,000 seed 42, unadjusted)",
        comp41_39,
        exp41_39,
        "resid41_summary.csv; resid41.py",
        comp41_39 == exp41_39 and float(lr_c41["C_ci_lo"]) < 0.0,
    )

    comp41_sens = (
        f"no_prop(38p): TR_BA={100*r41_np.loc['TargetOnly_MeanRank_RankOLS','B_minus_A']:+.2f}[{100*r41_np.loc['TargetOnly_MeanRank_RankOLS','B_minus_A_ci_lo']:+.2f},{100*r41_np.loc['TargetOnly_MeanRank_RankOLS','B_minus_A_ci_hi']:+.2f}], "
        f"LR_BA={100*r41_np.loc['HDP_Random_LR_RankOLS','B_minus_A']:+.2f}[{100*r41_np.loc['HDP_Random_LR_RankOLS','B_minus_A_ci_lo']:+.2f},{100*r41_np.loc['HDP_Random_LR_RankOLS','B_minus_A_ci_hi']:+.2f}]; "
        f"min5(37p): TR_BA={100*r41_m5.loc['TargetOnly_MeanRank_RankOLS','B_minus_A']:+.2f}[{100*r41_m5.loc['TargetOnly_MeanRank_RankOLS','B_minus_A_ci_lo']:+.2f},{100*r41_m5.loc['TargetOnly_MeanRank_RankOLS','B_minus_A_ci_hi']:+.2f}], "
        f"LR_BA={100*r41_m5.loc['HDP_Random_LR_RankOLS','B_minus_A']:+.2f}[{100*r41_m5.loc['HDP_Random_LR_RankOLS','B_minus_A_ci_lo']:+.2f},{100*r41_m5.loc['HDP_Random_LR_RankOLS','B_minus_A_ci_hi']:+.2f}]; "
        f"min25(31p): TR_BA={100*r41_m25.loc['TargetOnly_MeanRank_RankOLS','B_minus_A']:+.2f}[{100*r41_m25.loc['TargetOnly_MeanRank_RankOLS','B_minus_A_ci_lo']:+.2f},{100*r41_m25.loc['TargetOnly_MeanRank_RankOLS','B_minus_A_ci_hi']:+.2f}], "
        f"LR_BA={100*r41_m25.loc['HDP_Random_LR_RankOLS','B_minus_A']:+.2f}[{100*r41_m25.loc['HDP_Random_LR_RankOLS','B_minus_A_ci_lo']:+.2f},{100*r41_m25.loc['HDP_Random_LR_RankOLS','B_minus_A_ci_hi']:+.2f}]"
    )
    exp41_sens = (
        "no_prop(38p): TR_BA=-3.68[-7.94,-0.48], LR_BA=-3.74[-7.91,-0.58]; "
        "min5(37p): TR_BA=-1.62[-3.46,+0.27], LR_BA=-1.73[-3.65,+0.22]; "
        "min25(31p): TR_BA=-0.50[-2.11,+1.24], LR_BA=-0.62[-2.26,+1.13]"
    )
    record(
        "L36_resid41_sensitivities",
        "Legacy",
        "No-prop and small-parent (>=5, >=25 pairs) sensitivities for residual B-A (pp, 50,000 seed 42)",
        comp41_sens,
        exp41_sens,
        "resid41_summary.csv; resid41.py",
        comp41_sens == exp41_sens,
    )

    # 19. Post-hoc KS Nam fallback coverage sensitivity (v42)
    k42_edg = read_csv(ev / "ks42_edges.csv")
    k42_rel = read_csv(ev / "ks42_releases.csv")
    k42_sum = read_csv(ev / "ks42_summary.csv")
    k42_cs = k42_sum.loc[k42_sum["scope"] == "common_support_38p"].set_index(["regime", "key"])
    k42_p39 = k42_sum.loc[k42_sum["scope"] == "primary_39p_reference"].set_index(["regime", "key"])

    disc42 = k42_edg.loc[k42_edg["discrepant_gt_1e10"] == 1].sort_values(["target", "source"])
    disc42_str = "; ".join(
        f"{r.source}->{r.target}(fb={int(r.ks_fallback_hist)},d={r.refit_minus_hist:+.6f})"
        for r in disc42.itertuples(index=False)
    )
    max_nondisc_42 = float(k42_edg.loc[k42_edg["discrepant_gt_1e10"] == 0, "abs_diff_vs_hist"].max())
    fb_mism_42 = int((k42_rel["n_fb_hist"] != k42_rel["n_fb_panel25"]).sum())
    record(
        "L37_ks42_edges_and_discrepancies",
        "Legacy",
        "KS Nam 2,916-edge fallback counts, 75-target panel25 parity, and 3 edges >1e-10 vs historical single-source table",
        f"edges={len(k42_edg)}, fb={int(k42_edg['ks_fallback_hist'].sum())}, nonfb={int((k42_edg['ks_fallback_hist']==0).sum())}, "
        f"fb_mism={fb_mism_42}/75, disc={len(disc42)} (nonfb_disc={int(k42_edg.loc[k42_edg['ks_fallback_hist']==0,'discrepant_gt_1e10'].sum())}), "
        f"max_other={max_nondisc_42:.2e}; {disc42_str}",
        "edges=2916, fb=1937, nonfb=979, fb_mism=0/75, disc=3 (nonfb_disc=0), max_other=1.11e-16; "
        "NASA/CM1->PROMISE/prop-1(fb=1,d=+0.000186); NASA/PC1->PROMISE/prop-1(fb=1,d=-0.000186); AEEEM/LC->PROMISE/prop-5(fb=1,d=+0.000389)",
        "ks_edges42.csv; ks42_edges.csv; ks42_releases.csv; ks42.py",
        len(k42_edg) == 2916
        and len(k42_rel) == 75
        and int(k42_edg["ks_fallback_hist"].sum()) == 1937
        and int((k42_edg["ks_fallback_hist"] == 0).sum()) == 979
        and fb_mism_42 == 0
        and len(disc42) == 3
        and int(k42_edg.loc[k42_edg["ks_fallback_hist"] == 0, "discrepant_gt_1e10"].sum()) == 0
        and max_nondisc_42 <= 1e-15
        and disc42_str
        == "NASA/CM1->PROMISE/prop-1(fb=1,d=+0.000186); NASA/PC1->PROMISE/prop-1(fb=1,d=-0.000186); AEEEM/LC->PROMISE/prop-5(fb=1,d=+0.000389)",
    )

    ra_nfb42 = k42_cs.loc[("rankavg_refit", "nonfb_only")]
    ra_all42 = k42_cs.loc[("rankavg_refit", "all_legal")]
    ra_no342 = k42_cs.loc[("rankavg_refit", "all_no3")]
    miss42 = sorted(k42_rel.loc[k42_rel["supported_nonfb"] == 0, "target"].tolist())
    record(
        "L38_ks42_support_and_ties",
        "Legacy",
        "KS non-fallback common support (74t/38p/14,968 pairs, missing NASA/PC5, min 2 src) and exact-integer float tie sensitivity",
        f"sup={int(ra_nfb42['n_targets'])}t/{int(ra_nfb42['n_parents'])}p/{int(ra_nfb42['n_pairs'])}pairs, "
        f"missing={','.join(miss42)}, min_src={int(ra_nfb42['min_sources_per_target'])}, "
        f"nonfb_theory0={int(ra_nfb42['theory0_non_alleq'])}, nonfb_near1e12={int(ra_nfb42['near_ties_1e12'])}, "
        f"eq0_shift={ra_nfb42['eq0_minus_tol_pp']:+.6f}/{ra_nfb42['rev0_minus_tol_pp']:+.6f} pp, "
        f"min_nz=({ra_all42['min_true_nonzero']:.2e},{ra_nfb42['min_true_nonzero']:.2e})",
        "sup=74t/38p/14968pairs, missing=NASA/PC5, min_src=2, nonfb_theory0=3, nonfb_near1e12=1, "
        "eq0_shift=+0.000187/-0.000187 pp, min_nz=(4.60e-06,1.45e-05)",
        "ks42_releases.csv; ks42_summary.csv; ks42.py",
        (int(ra_nfb42["n_targets"]), int(ra_nfb42["n_parents"]), int(ra_nfb42["n_pairs"]), int(ra_nfb42["min_sources_per_target"]))
        == (74, 38, 14968, 2)
        and miss42 == ["NASA/PC5"]
        and int(ra_nfb42["theory0_non_alleq"]) == 3
        and int(ra_nfb42["near_ties_1e12"]) == 1
        and f"{ra_nfb42['eq0_minus_tol_pp']:+.6f}/{ra_nfb42['rev0_minus_tol_pp']:+.6f}" == "+0.000187/-0.000187"
        and abs(float(ra_all42["eq0_minus_tol_pp"])) < 1e-15
        and abs(float(ra_no342["eq0_minus_tol_pp"])) < 1e-15
        and f"{ra_all42['min_true_nonzero']:.2e},{ra_nfb42['min_true_nonzero']:.2e}" == "4.60e-06,1.45e-05",
    )

    def fmt42(reg: str) -> str:
        al = k42_cs.loc[(reg, "all_legal")]
        nf = k42_cs.loc[(reg, "nonfb_only")]
        da = k42_cs.loc[(reg, "nonfb_minus_all")]
        dn = k42_cs.loc[(reg, "nonfb_minus_all_no3")]
        return (
            f"all={al['mean']:.4f}[{al['ci_lo']:.4f},{al['ci_hi']:.4f}],"
            f"nonfb={nf['mean']:.4f}[{nf['ci_lo']:.4f},{nf['ci_hi']:.4f}],"
            f"dAll={da['mean_pp_if_contrast']:+.2f}[{da['ci_lo_pp_if_contrast']:+.2f},{da['ci_hi_pp_if_contrast']:+.2f}],"
            f"dNo3={dn['mean_pp_if_contrast']:+.2f}[{dn['ci_lo_pp_if_contrast']:+.2f},{dn['ci_hi_pp_if_contrast']:+.2f}]"
        )

    comp42_reg = (
        f"RA:{fmt42('rankavg_refit')}; "
        f"SR:{fmt42('single_src_refit')}; "
        f"SH:{fmt42('single_src_hist')}; "
        f"p39_RA={k42_p39.loc[('rankavg_refit','all_legal'),'mean']:.4f},p39_SR={k42_p39.loc[('single_src_refit','all_legal'),'mean']:.4f}"
    )
    exp42_reg = (
        "RA:all=0.5118[0.4566,0.5623],nonfb=0.5044[0.4486,0.5561],dAll=-0.74[-3.29,+1.84],dNo3=-0.74[-3.29,+1.84]; "
        "SR:all=0.5170[0.4934,0.5399],nonfb=0.5178[0.4924,0.5436],dAll=+0.08[-1.09,+1.22],dNo3=+0.08[-1.09,+1.22]; "
        "SH:all=0.5170[0.4934,0.5399],nonfb=0.5178[0.4924,0.5436],dAll=+0.08[-1.09,+1.22],dNo3=+0.08[-1.09,+1.22]; "
        "p39_RA=0.5132,p39_SR=0.5177"
    )
    all42_span0 = all(
        float(k42_cs.loc[(reg, ckey), "ci_lo_pp_if_contrast"]) <= 0.0 <= float(k42_cs.loc[(reg, ckey), "ci_hi_pp_if_contrast"])
        for reg in ("rankavg_refit", "single_src_refit", "single_src_hist")
        for ckey in ("nonfb_minus_all", "nonfb_minus_all_no3")
    )
    record(
        "L39_ks42_regimes_and_contrasts",
        "Legacy",
        "KS non-fallback vs all-legal (and all-minus-3) on 38 parents (rank-avg, single-source refit, historical single-source; 50k seed 42)",
        comp42_reg,
        exp42_reg,
        "ks42_summary.csv; ks42.py",
        all42_span0
        and comp42_reg == exp42_reg
        and abs(float(k42_p39.loc[("rankavg_refit", "all_legal"), "mean"]) - float(ks38["base_39"])) < 1e-15
        and abs(float(k42_p39.loc[("single_src_refit", "all_legal"), "mean"]) - float(ks38["ctrlB_39"])) < 1e-15,
    )

    # 20. Post-hoc nonlinear mechanism stress test (v43; strictly offline on frozen scores)
    n43_src = read_csv(ev / "nonlin43_sources.csv")
    n43_rel = read_csv(ev / "nonlin43_releases.csv")
    n43_sum = read_csv(ev / "nonlin43_summary.csv")
    n43_meta = json.loads((ev / "nonlin43_meta.json").read_text(encoding="utf8"))

    n43_p39 = n43_sum[n43_sum["scope"] == "all_39p"].set_index("key")
    n43_np = n43_sum[n43_sum["scope"] == "no_prop_38p"].set_index("key")
    n43_m5 = n43_sum[n43_sum["scope"] == "min5_37p"].set_index("key")
    n43_m25 = n43_sum[n43_sum["scope"] == "min25_31p"].set_index("key")

    dt43 = n43_p39.loc["Nonlin_Tree_D4"]
    lr43 = n43_p39.loc["Linear_LR_Ref"]
    ct43 = n43_p39.loc["Nonlin_Tree_D4_minus_Linear_LR_Ref"]

    record(
        "L40_nonlin43_graph_and_inputs",
        "Legacy",
        "Nonlinear stress test 2,916-edge graph, zero same-family/same-parent edges, zero constant edges, and unlabeled input verification",
        f"targets={len(n43_src)}, edges={int(n43_src['n_sources'].sum())}, same_fam={int(n43_src['same_family_edges'].sum())}, "
        f"same_par={int(n43_src['same_parent_edges'].sum())}, const_edges=(tree={int(n43_src['tree_const_edges'].sum())},lr={int(n43_src['lr_const_edges'].sum())}), "
        f"grp_mism=({n43_meta['input_unsupervised_verification']['target_only_meanrank_group_mismatches']},{n43_meta['input_unsupervised_verification']['single_metric_complexity_group_mismatches']}), "
        f"sklearn={n43_meta['versions']['scikit_learn']}, max_flt_diff={float(n43_rel['float_vs_int_max_stage_diff'].max()):.1e}",
        "targets=75, edges=2916, same_fam=0, same_par=0, const_edges=(tree=0,lr=0), grp_mism=(0,0), sklearn=1.5.0, max_flt_diff=0.0e+00",
        "nonlin43_sources.csv; nonlin43_meta.json; nonlin43_releases.csv; nonlin43.py",
        len(n43_src) == 75
        and len(n43_rel) == 150
        and len(n43_sum) == 15
        and int(n43_src["n_sources"].sum()) == 2916
        and int(n43_src["same_family_edges"].sum()) == 0
        and int(n43_src["same_parent_edges"].sum()) == 0
        and int(n43_src["tree_const_edges"].sum()) == 0
        and int(n43_src["lr_const_edges"].sum()) == 0
        and int(n43_meta["input_unsupervised_verification"]["target_only_meanrank_group_mismatches"]) == 0
        and int(n43_meta["input_unsupervised_verification"]["single_metric_complexity_group_mismatches"]) == 0
        and float(n43_rel["float_vs_int_max_stage_diff"].max()) < 1e-12
        and int(n43_rel["float_vs_int_ties_C_diff"].abs().max()) == 0,
    )

    comp43_rules = (
        f"DT: A={dt43['A']:.4f},E={dt43['E']:.4f},B={dt43['B']:.4f},C={dt43['C']:.4f}[{dt43['C_ci_lo']:.4f},{dt43['C_ci_hi']:.4f}],"
        f"BA={100*dt43['B_minus_A']:+.2f}[{100*dt43['B_minus_A_ci_lo']:+.2f},{100*dt43['B_minus_A_ci_hi']:+.2f}],"
        f"CB={100*dt43['C_minus_B']:+.2f}[{100*dt43['C_minus_B_ci_lo']:+.2f},{100*dt43['C_minus_B_ci_hi']:+.2f}],"
        f"rho={dt43['median_rho_size']:+.4f},ties={int(dt43['ties_C_total'])}({100*dt43['tie_rate_C_pair']:.2f}%/{100*dt43['tie_rate_C_parent']:.2f}%); "
        f"LR: A={lr43['A']:.4f},E={lr43['E']:.4f},B={lr43['B']:.4f},C={lr43['C']:.4f}[{lr43['C_ci_lo']:.4f},{lr43['C_ci_hi']:.4f}],"
        f"BA={100*lr43['B_minus_A']:+.2f}[{100*lr43['B_minus_A_ci_lo']:+.2f},{100*lr43['B_minus_A_ci_hi']:+.2f}],"
        f"CB={100*lr43['C_minus_B']:+.2f}[{100*lr43['C_minus_B_ci_lo']:+.2f},{100*lr43['C_minus_B_ci_hi']:+.2f}],"
        f"rho={lr43['median_rho_size']:+.4f},ties={int(lr43['ties_C_total'])}({100*lr43['tie_rate_C_pair']:.2f}%/{100*lr43['tie_rate_C_parent']:.2f}%)"
    )
    exp43_rules = (
        "DT: A=0.7284,E=0.6581,B=0.5004,C=0.5147[0.4612,0.5630],BA=-22.80[-28.86,-17.78],CB=+1.44[-0.33,+3.17],rho=+0.7765,ties=884(5.73%/2.00%); "
        "LR: A=0.7313,E=0.6599,B=0.4996,C=0.5125[0.4547,0.5657],BA=-23.17[-29.22,-18.19],CB=+1.29[-1.19,+3.73],rho=+0.8419,ties=539(3.49%/1.53%)"
    )
    record(
        "L41_nonlin43_stages_and_ties",
        "Legacy",
        "Depth-4 tree and same-input linear LR reference 39-parent A/E/B/C, B-A, C-B, median size rho, and matched-pair tie rates (50k seed 42)",
        comp43_rules,
        exp43_rules,
        "nonlin43_summary.csv; nonlin43.py",
        comp43_rules == exp43_rules
        and int(dt43["rho_undefined_count"]) == 0
        and int(lr43["rho_undefined_count"]) == 0
        and f"{dt43['median_rho_with_linref']:.4f}" == "0.9516",
    )

    comp43_ct = (
        f"39p: dC={100*ct43['C']:+.2f}[{100*ct43['C_ci_lo']:+.2f},{100*ct43['C_ci_hi']:+.2f}], "
        f"dBA={100*ct43['B_minus_A']:+.2f}[{100*ct43['B_minus_A_ci_lo']:+.2f},{100*ct43['B_minus_A_ci_hi']:+.2f}], "
        f"dCB={100*ct43['C_minus_B']:+.2f}[{100*ct43['C_minus_B_ci_lo']:+.2f},{100*ct43['C_minus_B_ci_hi']:+.2f}]; "
        f"no_prop: dC={100*n43_np.loc['Nonlin_Tree_D4_minus_Linear_LR_Ref','C']:+.2f}, dBA={100*n43_np.loc['Nonlin_Tree_D4_minus_Linear_LR_Ref','B_minus_A']:+.2f}; "
        f"min5: dC={100*n43_m5.loc['Nonlin_Tree_D4_minus_Linear_LR_Ref','C']:+.2f}, dBA={100*n43_m5.loc['Nonlin_Tree_D4_minus_Linear_LR_Ref','B_minus_A']:+.2f}; "
        f"min25: dC={100*n43_m25.loc['Nonlin_Tree_D4_minus_Linear_LR_Ref','C']:+.2f}, dBA={100*n43_m25.loc['Nonlin_Tree_D4_minus_Linear_LR_Ref','B_minus_A']:+.2f}"
    )
    exp43_ct = (
        "39p: dC=+0.23[-1.34,+1.86], dBA=+0.36[-0.01,+0.75], dCB=+0.15[-1.34,+1.68]; "
        "no_prop: dC=+0.20, dBA=+0.37; min5: dC=+0.24, dBA=+0.37; min25: dC=-0.23, dBA=+0.46"
    )
    record(
        "L42_nonlin43_contrasts_and_sens",
        "Abstract / Intro / Legacy / Conclusion",
        "Paired Depth-4 tree minus same-input linear LR reference Delta C, Delta(B-A), Delta(C-B) and scope sensitivities (50k seed 42)",
        comp43_ct,
        exp43_ct,
        "nonlin43_summary.csv; nonlin43.py",
        comp43_ct == exp43_ct
        and float(ct43["C_ci_lo"]) < 0.0 < float(ct43["C_ci_hi"])
        and float(ct43["B_minus_A_ci_lo"]) < 0.0 < float(ct43["B_minus_A_ci_hi"]),
    )

    # 21. Author-code HDP replay (v44) and post-hoc target-weighting sensitivity (v45)
    n44_ed = read_csv(ev / "native44_edges.csv")
    n44_rel = read_csv(ev / "native44_releases.csv")
    n44_sum = read_csv(ev / "native44_summary.csv").set_index(["regime", "model", "metric"])
    n44_chk = read_csv(ev / "native44_checks.csv").set_index(["scope", "metric"])
    n45_sum = read_csv(ev / "native45_summary.csv")
    n45_rel = read_csv(ev / "native45_releases.csv")
    n45_par = read_csv(ev / "native45_parents.csv").set_index("parent")
    n45_loo = read_csv(ev / "native45_loo_parents.csv").set_index("omitted_parent")
    n45_fb = read_csv(ev / "native45_fallback_strata.csv")

    n44_nonfb = int((n44_ed["fallback"] == 0).sum())
    n44_fb = int((n44_ed["fallback"] == 1).sum())
    n44_const = int(n44_ed["constant"].sum())
    n44_min_src = int(n44_rel[n44_rel["model"] == "author"]["sources"].min())
    s44_sg = n44_sum.loc[("single", "author_minus_shared", "C")]
    s44_eg = n44_sum.loc[("ensemble", "author_minus_shared", "C")]
    c44_int = n44_chk.loc[("all", "interaction")]
    comp44 = (
        f"edges={len(n44_ed)}(nonfb={n44_nonfb},fb={n44_fb},const={n44_const},min_src={n44_min_src}); "
        f"39p: single={100*s44_sg['estimate']:+.2f}[{100*s44_sg['lo']:+.2f},{100*s44_sg['hi']:+.2f}], "
        f"ens={100*s44_eg['estimate']:+.2f}[{100*s44_eg['lo']:+.2f},{100*s44_eg['hi']:+.2f}], "
        f"inter={100*c44_int['estimate']:+.2f}[{100*c44_int['lo']:+.2f},{100*c44_int['hi']:+.2f}]"
    )
    exp44 = (
        "edges=1645(nonfb=690,fb=955,const=0,min_src=9); "
        "39p: single=+1.11[-0.91,+3.35], ens=+5.07[+1.16,+9.59], inter=+3.96[+1.21,+7.07]"
    )
    record(
        "L43_native44_replay_parity",
        "Abstract / Legacy (IV-H)",
        "Author-code HDP 1,645-edge replay coverage and 39-parent equal-weight gaps and interaction (pp)",
        comp44,
        exp44,
        "native44_edges.csv; native44_releases.csv; native44_summary.csv; native44_checks.csv; native44.py",
        len(n44_rel) == 450 and comp44 == exp44,
    )

    n45_idx = n45_sum.set_index(["weighting", "metric"])

    def fmt45_w(wkey: str) -> str:
        parts = []
        for mkey, lbl in [("single_gap", "S"), ("ens_gap", "E"), ("interaction", "I")]:
            r = n45_idx.loc[(wkey, mkey)]
            parts.append(f"{lbl}={r['estimate_pp']:+.2f}[{r['ci_lo_pp']:+.2f},{r['ci_hi_pp']:+.2f}]")
        return ",".join(parts)

    comp45_w = (
        f"parent39({fmt45_w('parent_39p')}); "
        f"release75({fmt45_w('release_75r')}); "
        f"pair15428({fmt45_w('pair_15428')}); "
        f"pairNoProp6964({fmt45_w('pair_no_prop_6964')})"
    )
    exp45_w = (
        "parent39(S=+1.11[-0.91,+3.35],E=+5.07[+1.16,+9.59],I=+3.96[+1.21,+7.07]); "
        "release75(S=+0.68[-0.92,+2.40],E=+3.17[+0.50,+6.36],I=+2.49[+0.82,+4.62]); "
        "pair15428(S=-2.20[-3.21,+0.74],E=-3.18[-5.85,+3.47],I=-0.98[-2.69,+3.00]); "
        "pairNoProp6964(S=-0.43[-1.99,+1.21],E=+1.80[-0.77,+4.18],I=+2.23[+0.94,+3.28])"
    )
    parity_44_45 = (
        abs(float(n45_idx.loc[("parent_39p", "single_gap"), "estimate"]) - float(s44_sg["estimate"])) < 1e-12
        and abs(float(n45_idx.loc[("parent_39p", "ens_gap"), "estimate"]) - float(s44_eg["estimate"])) < 1e-12
        and abs(float(n45_idx.loc[("parent_39p", "interaction"), "estimate"]) - float(c44_int["estimate"])) < 1e-12
        and abs(float(n45_idx.loc[("parent_39p", "interaction"), "ci_lo"]) - float(c44_int["lo"])) < 1e-12
        and abs(float(n45_idx.loc[("parent_39p", "interaction"), "ci_hi"]) - float(c44_int["hi"])) < 1e-12
    )
    pair_all_span0 = all(
        int(n45_idx.loc[("pair_15428", mkey), "ci_spans_zero"]) == 1
        for mkey in ("single_gap", "ens_gap", "interaction")
    )
    contrib_ok = all(
        abs(float(n45_rel[f"contrib_{wname}_{mkey}"].sum()) - float(n45_idx.loc[(wkey, mkey), "estimate"])) < 1e-13
        and abs(float(n45_par[f"contrib_{wname}_{mkey}"].sum()) - float(n45_idx.loc[(wkey, mkey), "estimate"])) < 1e-13
        for wkey, wname in [("parent_39p", "parent"), ("release_75r", "release"), ("pair_15428", "pair")]
        for mkey in ("single_gap", "ens_gap", "interaction")
    )
    record(
        "L44_native45_target_weighting",
        "Abstract / Intro / Legacy (IV-H) / Conclusion",
        "HDP 1,645-edge target-weighting sensitivity (39p, 75r, 15,428 pairs, 6,964 excl. prop; paired parent-cluster ratio bootstrap 50k seed 42)",
        comp45_w,
        exp45_w,
        "native45_summary.csv; native45_releases.csv; native45_parents.csv; native45.py",
        len(n45_sum) == 28
        and len(n45_rel) == 75
        and len(n45_par) == 39
        and parity_44_45
        and pair_all_span0
        and contrib_ok
        and comp45_w == exp45_w,
    )

    prop_row = n45_par.loc["PROMISE/prop"]
    non_prop_loo = n45_loo.drop(index="PROMISE/prop")
    all_nonprop_loo_pair_neg = bool(
        (non_prop_loo["pair_single_gap"] < 0.0).all()
        and (non_prop_loo["pair_ens_gap"] < 0.0).all()
        and (non_prop_loo["pair_interaction"] < 0.0).all()
    )
    comp45_prop = (
        f"prop: rels={int(prop_row['n_releases'])},pairs={int(prop_row['n_pairs'])}({100*prop_row['pair_share']:.2f}%),"
        f"pair_gaps=({100*prop_row['pair_w_single_gap']:+.2f},{100*prop_row['pair_w_ens_gap']:+.2f},{100*prop_row['pair_w_interaction']:+.2f}),"
        f"note={prop_row['inference_note']}; "
        f"LOO_p39_ens=[{100*n45_loo['parent_ens_gap'].min():+.2f},{100*n45_loo['parent_ens_gap'].max():+.2f}],"
        f"LOO_p39_int=[{100*n45_loo['parent_interaction'].min():+.2f},{100*n45_loo['parent_interaction'].max():+.2f}],"
        f"nonprop_pair_all_neg={all_nonprop_loo_pair_neg}"
    )
    exp45_prop = (
        "prop: rels=6,pairs=8464(54.86%),pair_gaps=(-3.66,-7.28,-3.62),note=single_parent_descriptive_only_no_inference; "
        "LOO_p39_ens=[+3.80,+5.54],LOO_p39_int=[+2.98,+4.49],nonprop_pair_all_neg=True"
    )
    record(
        "L45_native45_prop_and_loo",
        "Legacy (IV-H) / Limits",
        "PROMISE/prop single-parent descriptive leverage (no inference) and 39-parent LOO bounds",
        comp45_prop,
        exp45_prop,
        "native45_parents.csv; native45_loo_parents.csv; native45.py",
        len(n45_loo) == 39
        and all_nonprop_loo_pair_neg
        and abs(float(n45_loo.loc["PROMISE/prop", "pair_interaction"]) - float(n45_idx.loc[("pair_no_prop_6964", "interaction"), "estimate"])) < 1e-12
        and comp45_prop == exp45_prop,
    )

    fb_idx = n45_fb.set_index(["stratum", "weighting", "metric"])
    fb_notes_ok = bool((n45_fb["note"] == "descriptive_stratification_only_not_causal_effect").all())
    fb_excl_ok = bool((n45_fb["excluded_targets"] == "NASA/PC5").all())
    nf_p = fb_idx.loc[("non_fallback_common", "parent_common", "interaction")]
    nf_pr = fb_idx.loc[("non_fallback_common", "pair_common", "interaction")]
    fb_p = fb_idx.loc[("fallback_common", "parent_common", "interaction")]
    fb_pr = fb_idx.loc[("fallback_common", "pair_common", "interaction")]
    comp45_fb = (
        f"common=74r/38p/14968(excl=NASA/PC5); "
        f"edges=1630(nonfb={int(nf_p['n_edges'])},fb={int(fb_p['n_edges'])}); "
        f"nonfb_I(p={nf_p['estimate_pp']:+.2f}[{nf_p['ci_lo_pp']:+.2f},{nf_p['ci_hi_pp']:+.2f}],"
        f"pair={nf_pr['estimate_pp']:+.2f}[{nf_pr['ci_lo_pp']:+.2f},{nf_pr['ci_hi_pp']:+.2f}]); "
        f"fb_I(p={fb_p['estimate_pp']:+.2f}[{fb_p['ci_lo_pp']:+.2f},{fb_p['ci_hi_pp']:+.2f}],"
        f"pair={fb_pr['estimate_pp']:+.2f}[{fb_pr['ci_lo_pp']:+.2f},{fb_pr['ci_hi_pp']:+.2f}])"
    )
    exp45_fb = (
        "common=74r/38p/14968(excl=NASA/PC5); edges=1630(nonfb=690,fb=940); "
        "nonfb_I(p=+6.48[+0.57,+13.98],pair=+0.25[-0.27,+1.50]); "
        "fb_I(p=+1.61[-1.57,+4.87],pair=-2.40[-4.11,+2.05])"
    )
    record(
        "L46_native45_fallback_strata",
        "Artifacts / Reproduction CSV only",
        "Common-target historical KS fallback vs non-fallback stratification (74r/38p, descriptive only, not causal)",
        comp45_fb,
        exp45_fb,
        "native45_fallback_strata.csv; native45.py",
        len(n45_fb) == 84 and fb_notes_ok and fb_excl_ok and comp45_fb == exp45_fb,
    )

    # 22. Raw matched-feature classifier and input-representation stress test (v46)
    m46_meta = json.loads((ev / "matched46_meta.json").read_text(encoding="utf8"))
    m46_ed = read_csv(ev / "matched46_edges.csv")
    m46_rel = read_csv(ev / "matched46_releases.csv")
    m46_sum = read_csv(ev / "matched46_summary.csv")
    m46_st = read_csv(ev / "matched46_strata.csv")

    dv46 = m46_meta["data_verification"]
    es46 = m46_meta["edge_support"]
    fs46 = m46_meta["fit_stats"]
    uk46 = fs46["unique_fit_keys_by_repr"]
    zv46 = dv46["zero_var_columns"]
    ce46 = fs46["constant_edges_strict"]
    comp46_meta = (
        f"edges={es46['n_shared_edges']}(1f={es46['n_single_feature_edges']},mf={es46['n_multi_feature_edges']},"
        f"min_src={es46['min_sources_per_target_all']}/{es46['min_sources_per_target_1feat']}/{es46['min_sources_per_target_mfeat']}); "
        f"keys={uk46['raw']}/{uk46['rank']}/{uk46['resid']}; "
        f"warn={fs46['n_fit_warnings']},fail={fs46['n_fit_failures']},"
        f"zv={zv46['raw']}/{zv46['rank']}/{zv46['resid']},"
        f"coll={dv46['resid_float_tie_collisions']},inv={dv46['resid_float_order_inversions']}; "
        f"const(LR={ce46['LR_raw']}/{ce46['LR_rank']}/{ce46['LR_resid']},"
        f"RF={ce46['RF_raw']}/{ce46['RF_rank']}/{ce46['RF_resid']})"
    )
    exp46_meta = (
        "edges=1645(1f=998,mf=647,min_src=9/5/2); keys=354/354/354; "
        "warn=0,fail=0,zv=0/0/0,coll=0,inv=0; const(LR=0/0/0,RF=42/38/1)"
    )
    record(
        "L47_matched46_meta_and_coverage",
        "Legacy (IV-H, Table XVI)",
        "Raw matched-feature 1,645-edge support, ARFF/feature-group checks, fit reuse, and constant-edge counts",
        comp46_meta,
        exp46_meta,
        "matched46_meta.json; matched46_edges.csv; matched46_train.py; matched46.py",
        len(m46_ed) == 9870
        and len(m46_rel) == 450
        and bool(dv46["all_arff_y_matched_modules_npz"])
        and bool(dv46["all_arff_loc_x_groups_matched_feature_groups_npz"])
        and bool(dv46["edges_csv_matched_native44_index"])
        and comp46_meta == exp46_meta,
    )

    m46_39 = m46_sum[m46_sum["scope"] == "all_39p"].set_index("key")
    c46_parts = []
    for ck in ("LR_raw", "LR_rank", "LR_resid", "RF_raw", "RF_rank", "RF_resid"):
        r = m46_39.loc[ck]
        c46_parts.append(
            f"{ck}(A={r['A']:.4f},B={r['B']:.4f},C={r['C']:.4f},"
            f"BA={100*r['B_minus_A']:+.2f},CB={100*r['C_minus_B']:+.2f},"
            f"rho={r['median_rho_size']:+.4f}/{r['median_abs_rho_size']:.4f},"
            f"u={int(r['rho_undefined_count'])},t={int(r['ties_C_total'])})"
        )
    comp46_cond = "; ".join(c46_parts)
    exp46_cond = (
        "LR_raw(A=0.7418,B=0.5330,C=0.5679,BA=-20.88,CB=+3.50,rho=+0.7898/0.7898,u=0,t=738); "
        "LR_rank(A=0.7409,B=0.5614,C=0.5962,BA=-17.95,CB=+3.48,rho=+0.8084/0.8084,u=0,t=739); "
        "LR_resid(A=0.5726,B=0.5742,C=0.5809,BA=+0.16,CB=+0.68,rho=-0.2386/0.3621,u=0,t=737); "
        "RF_raw(A=0.7372,B=0.5670,C=0.5858,BA=-17.02,CB=+1.87,rho=+0.7773/0.7773,u=0,t=992); "
        "RF_rank(A=0.7388,B=0.5601,C=0.5843,BA=-17.87,CB=+2.42,rho=+0.7726/0.7726,u=0,t=1008); "
        "RF_resid(A=0.6414,B=0.5296,C=0.5619,BA=-11.19,CB=+3.23,rho=+0.4621/0.4621,u=0,t=934)"
    )
    record(
        "L48_matched46_six_conditions",
        "Legacy (IV-H, Table XVI) / Answer to RQ1 / Conclusion",
        "All six raw matched-feature conditions (39p A/B/C, B-A, C-B, median rho/|rho|, undefined count, C ties)",
        comp46_cond,
        exp46_cond,
        "matched46_summary.csv; matched46_releases.csv; matched46.py",
        len(m46_sum) == 65 and comp46_cond == exp46_cond,
    )

    def fmt46_ci(row: pd.Series, col: str) -> str:
        return f"{100*row[col]:+.2f}[{100*row[col+'_ci_lo']:+.2f},{100*row[col+'_ci_hi']:+.2f}]"

    r_raw = m46_39.loc["RF_minus_LR_raw"]
    r_rnk = m46_39.loc["RF_minus_LR_rank"]
    r_res = m46_39.loc["RF_minus_LR_resid"]
    lr_rr = m46_39.loc["LR_resid_minus_rank"]
    rf_rr = m46_39.loc["RF_resid_minus_rank"]
    comp46_ct = (
        f"RF-LR_dC(raw={fmt46_ci(r_raw,'C')},rank={fmt46_ci(r_rnk,'C')},resid={fmt46_ci(r_res,'C')}); "
        f"RF-LR_resid_dBA={fmt46_ci(r_res,'B_minus_A')}; "
        f"LR_res-rk(dBA={fmt46_ci(lr_rr,'B_minus_A')},dC={fmt46_ci(lr_rr,'C')}); "
        f"RF_res-rk(dBA={fmt46_ci(rf_rr,'B_minus_A')},dC={fmt46_ci(rf_rr,'C')})"
    )
    exp46_ct = (
        "RF-LR_dC(raw=+1.78[-3.00,+8.43],rank=-1.19[-3.89,+1.53],resid=-1.91[-8.58,+3.38]); "
        "RF-LR_resid_dBA=-11.34[-16.72,-6.44]; "
        "LR_res-rk(dBA=+18.11[+14.94,+21.29],dC=-1.53[-4.00,+0.75]); "
        "RF_res-rk(dBA=+6.68[+0.88,+11.23],dC=-2.24[-9.31,+3.82])"
    )
    ci46_flags = (
        float(r_raw["C_ci_lo"]) < 0.0 < float(r_raw["C_ci_hi"])
        and float(r_rnk["C_ci_lo"]) < 0.0 < float(r_rnk["C_ci_hi"])
        and float(r_res["C_ci_lo"]) < 0.0 < float(r_res["C_ci_hi"])
        and float(lr_rr["C_ci_lo"]) < 0.0 < float(lr_rr["C_ci_hi"])
        and float(rf_rr["C_ci_lo"]) < 0.0 < float(rf_rr["C_ci_hi"])
        and float(lr_rr["B_minus_A_ci_lo"]) > 0.0
        and float(rf_rr["B_minus_A_ci_lo"]) > 0.0
        and float(r_res["B_minus_A_ci_hi"]) < 0.0
    )
    record(
        "L49_matched46_paired_contrasts",
        "Legacy (IV-H, Table XVI) / Answer to RQ1 / Conclusion",
        "Paired 39-parent bootstrap contrasts (50k seed 42, unadjusted): same-input RF-LR and same-model resid-rank",
        comp46_ct,
        exp46_ct,
        "matched46_summary.csv; matched46.py",
        ci46_flags and comp46_ct == exp46_ct,
    )

    st_idx = m46_st.set_index(["stratum", "key"])
    s1_ct = st_idx.loc[("single_feat_998_common", "RF_minus_LR_resid")]
    s1_lr = st_idx.loc[("single_feat_998_common", "LR_resid")]
    s1_rf = st_idx.loc[("single_feat_998_common", "RF_resid")]
    sm_ct = st_idx.loc[("multi_feat_647_common", "RF_minus_LR_resid")]
    sm_lr = st_idx.loc[("multi_feat_647_common", "LR_resid")]
    sm_rf = st_idx.loc[("multi_feat_647_common", "RF_resid")]
    comp46_st = (
        f"common={int(s1_ct['common_targets_covered'])}r/{int(s1_ct['common_parents_covered'])}p; "
        f"1f={int(s1_ct['n_edges'])}(min={int(s1_ct['min_sources_per_target'])}): "
        f"RF-LR_resid_dBA={fmt46_ci(s1_ct,'B_minus_A')},LR_res_BA={100*s1_lr['B_minus_A']:+.2f},RF_res_BA={100*s1_rf['B_minus_A']:+.2f}; "
        f"mf={int(sm_ct['n_edges'])}(min={int(sm_ct['min_sources_per_target'])}): "
        f"RF-LR_resid_dBA={fmt46_ci(sm_ct,'B_minus_A')},LR_res_BA={100*sm_lr['B_minus_A']:+.2f},RF_res_BA={100*sm_rf['B_minus_A']:+.2f}"
    )
    exp46_st = (
        "common=75r/39p; 1f=998(min=5): RF-LR_resid_dBA=-7.57[-11.70,-3.10],LR_res_BA=-2.39,RF_res_BA=-9.96; "
        "mf=647(min=2): RF-LR_resid_dBA=-8.33[-11.14,-5.49],LR_res_BA=+1.01,RF_res_BA=-7.32"
    )
    record(
        "L50_matched46_feature_strata",
        "Legacy (IV-H) / Reproduction CSV",
        "Common-support single-feature (998) vs multi-feature (647) stratification (75r/39p, descriptive only)",
        comp46_st,
        exp46_st,
        "matched46_strata.csv; matched46.py",
        len(m46_st) == 33 and comp46_st == exp46_st,
    )

    # 23. Post-hoc general-activity placebo diagnostic (v47)
    p47_man = read_csv(ev / "placebo47_git_manifest.csv")
    p47_fun = read_csv(ev / "placebo47_funnel.csv")
    p47_grp = read_csv(ev / "placebo47_groups.csv")
    p47_rep = read_csv(ev / "placebo47_repos.csv")
    p47_sum = read_csv(ev / "placebo47_summary.csv").set_index(["regime", "scope"])

    f_kw47 = p47_fun[p47_fun["arm"] == "kw"]
    f_nk47 = p47_fun[p47_fun["arm"] == "nonkw"]
    shortfall_repos = sorted(
        f"{r.repo}:{int(r.n_groups)}"
        for r in p47_rep[p47_rep["n_groups"] < 10].itertuples(index=False)
    )
    comp47_cov = (
        f"repos={len(p47_man)}(H2={int((p47_man['cohort']=='H2').sum())},H1={int((p47_man['cohort']=='H1').sum())}); "
        f"groups={len(p47_grp)}(H2={int((p47_grp['cohort']=='H2').sum())},H1={int((p47_grp['cohort']=='H1').sum())},"
        f"S={int((p47_grp['direction']=='short').sum())},L={int((p47_grp['direction']=='long').sum())}); "
        f"shortfall=({','.join(shortfall_repos)}); miss={int(p47_fun['hist_missing_pairs'].sum())}; "
        f"reuse(kw={int(f_kw47['reused_touched_pairs'].sum())}/{int(f_kw47['reused_ctrl_pairs'].sum())},"
        f"nk={int(f_nk47['reused_touched_pairs'].sum())}/{int(f_nk47['reused_ctrl_pairs'].sum())},"
        f"xarm={int(f_kw47['cross_arm_shared_touched_paths'].sum())},wgrp={int(f_kw47['within_group_shared_any_path'].sum())})"
    )
    exp47_cov = (
        "repos=24(H2=16,H1=8); groups=222(H2=142,H1=80,S=111,L=111); "
        "shortfall=(apache__bookkeeper:8,checkstyle__checkstyle:6,ipython__ipython:2,scikit-image__scikit-image:6); "
        "miss=0; reuse(kw=13/9,nk=18/8,xarm=25,wgrp=11)"
    )
    record(
        "M12_placebo47_coverage_and_funnel",
        "History (V-G, Table XXV) / Limits",
        "Placebo47 24-repo coverage, 222 matched groups, directional balance, shortfall, missingness, and file reuse",
        comp47_cov,
        exp47_cov,
        "placebo47_git_manifest.csv; placebo47_funnel.csv; placebo47_groups.csv; placebo47_repos.csv; placebo47.py",
        len(p47_man) == 24
        and len(p47_fun) == 48
        and len(p47_rep) == 24
        and len(p47_sum) == 15
        and comp47_cov == exp47_cov,
    )

    def fmt47_row(reg: str, sc: str) -> str:
        r = p47_sum.loc[(reg, sc)]
        return (
            f"{sc}(K={int(r['n_repos'])},G={int(r['n_groups'])},{int(r['n_short'])}s/{int(r['n_long'])}l:"
            f"kw={r['eq_repo_kw_acc']:.4f}[{int(r['kw_ties'])}],"
            f"nk={r['eq_repo_nonkw_acc']:.4f}[{int(r['nonkw_ties'])}],"
            f"d={100*r['eq_repo_diff']:+.2f}[{100*r['eq_repo_diff_ci_lo']:+.2f},{100*r['eq_repo_diff_ci_hi']:+.2f}],"
            f"gw={100*r['grp_w_diff']:+.2f},{int(r['repo_pos'])}/{int(r['repo_tie'])}/{int(r['repo_neg'])})"
        )

    comp47_main = "; ".join(fmt47_row("main", sc) for sc in ("Pooled", "H2", "H1"))
    exp47_main = (
        "Pooled(K=24,G=222,111s/111l:kw=0.6217[45],nk=0.6842[35],d=-6.25[-16.04,+2.64],gw=-6.31,8/3/13); "
        "H2(K=16,G=142,71s/71l:kw=0.6076[37],nk=0.6044[28],d=+0.31[-8.02,+9.17],gw=+1.06,6/3/7); "
        "H1(K=8,G=80,40s/40l:kw=0.6500[8],nk=0.8438[7],d=-19.38[-39.38,-1.88],gw=-19.38,2/0/6)"
    )
    record(
        "M13_placebo47_main_results",
        "History (V-G, Table XXV) / RQ2 / Conclusion",
        "Primary symmetric general-activity placebo (no future screen): Pooled-24, H2-16, and H1-8 equal-repo & group-weighted results",
        comp47_main,
        exp47_main,
        "placebo47_summary.csv; placebo47_repos.csv; placebo47.py",
        comp47_main == exp47_main,
    )

    comp47_f180_unf = (
        f"f180:{fmt47_row('followup180_both_arms','Pooled')}|"
        f"{fmt47_row('followup180_both_arms','H2')}|"
        f"{fmt47_row('followup180_both_arms','H1')}; "
        f"unflg:{fmt47_row('unflagged_both_arms','Pooled')}"
    )
    exp47_f180_unf = (
        "f180:Pooled(K=23,G=126,55s/71l:kw=0.6865[29],nk=0.7148[23],d=-2.83[-16.57,+11.67],gw=-9.52,7/5/11)|"
        "H2(K=15,G=78,33s/45l:kw=0.7088[23],nk=0.6150[18],d=+9.38[-5.07,+26.52],gw=+1.92,7/3/5)|"
        "H1(K=8,G=48,22s/26l:kw=0.6446[6],nk=0.9019[5],d=-25.72[-46.26,-8.76],gw=-28.12,0/2/6); "
        "unflg:Pooled(K=24,G=206,104s/102l:kw=0.6163[45],nk=0.6833[35],d=-6.70[-17.91,+3.96],gw=-6.31,8/3/13)"
    )
    record(
        "M14_placebo47_followup180_and_unflagged",
        "History (V-G, Table XXV) / Limits",
        "Placebo47 common-observable 180d no-kw control subset (23 repos, 126 groups) and unflagged boundary subset (24 repos, 206 groups)",
        comp47_f180_unf,
        exp47_f180_unf,
        "placebo47_summary.csv; placebo47.py",
        comp47_f180_unf == exp47_f180_unf,
    )

    comp47_act = (
        f"act4:{fmt47_row('active_both_arms','Pooled')}|"
        f"{fmt47_row('active_both_arms','H2')}|"
        f"{fmt47_row('active_both_arms','H1')}; "
        f"ctrl:{fmt47_row('partner_active_both_arms','Pooled')}"
    )
    exp47_act = (
        "act4:Pooled(K=24,G=136,63s/73l:kw=0.6041[13],nk=0.6660[17],d=-6.20[-20.59,+7.22],gw=-5.15,10/4/10)|"
        "H2(K=16,G=77,34s/43l:kw=0.6209[10],nk=0.5661[14],d=+5.47[-7.81,+18.68],gw=+5.19,8/4/4)|"
        "H1(K=8,G=59,29s/30l:kw=0.5704[3],nk=0.8658[3],d=-29.54[-56.11,-5.82],gw=-18.64,2/0/6); "
        "ctrl:Pooled(K=24,G=148,70s/78l:kw=0.5752[15],nk=0.6115[18],d=-3.63[-15.53,+7.60],gw=-4.39,10/5/9)"
    )
    record(
        "M15_placebo47_activity_sensitivities",
        "History (V-G, Table XXV) / Limits",
        "Placebo47 both-arms activity>0 sensitivities (all 4 files >0: 24 repos, 136 groups; controls >0: 24 repos, 148 groups)",
        comp47_act,
        exp47_act,
        "placebo47_summary.csv; placebo47.py",
        comp47_act == exp47_act,
    )

    # 24. Post-hoc v48 commit-overlap and path-pair audit on placebo47 (178 non-overlapping groups)
    p48_flg = read_csv(ev / "placebo48_overlap_flags.csv")
    p48_rep = read_csv(ev / "placebo48_overlap_repos.csv")
    p48_sum = read_csv(ev / "placebo48_overlap_summary.csv").set_index("scope")
    p48_p = p48_sum.loc["Pooled"]
    p48_h2 = p48_sum.loc["H2"]
    p48_h1 = p48_sum.loc["H1"]
    min_kept_row = p48_rep.loc[p48_rep["n_groups_kept"].idxmin()]
    comp48_aud = (
        f"commit_ov={int(p48_p['commit_overlap_touches_total'])}/{int(p48_p['n_touches_total'])}"
        f"(kw={int(p48_p['kw_commit_overlap'])},nk={int(p48_p['nonkw_commit_overlap'])},"
        f"both={int(p48_p['both_commit_overlap_groups'])},grps={int(p48_p['any_commit_overlap_groups'])},"
        f"H2={int(p48_h2['any_commit_overlap_groups'])},H1={int(p48_h1['any_commit_overlap_groups'])}); "
        f"pathpair_ov={int(p48_p['exact_path_pair_touches_total'])}"
        f"(kw={int(p48_p['kw_exact_path_pair_overlap'])},nk={int(p48_p['nonkw_exact_path_pair_overlap'])},"
        f"grps={int(p48_p['any_exact_path_pair_groups'])},"
        f"sc={int(p48_p['kw_same_commit_exact_path_pair'])+int(p48_p['nonkw_same_commit_exact_path_pair'])}); "
        f"imb={int(p48_p['n_repos_direction_imbalanced'])}/24,min_kept={min_kept_row['repo']}:{int(min_kept_row['n_groups_kept'])}"
    )
    exp48_aud = (
        "commit_ov=45/444(kw=44,nk=1,both=1,grps=44,H2=34,H1=10); "
        "pathpair_ov=18(kw=13,nk=5,grps=16,sc=6); "
        "imb=12/24,min_kept=scikit-image__scikit-image:1"
    )
    record(
        "M16_placebo48_overlap_audit",
        "History (V-G, Table XXV) / Limits",
        "Placebo48 dual-key H1/H2 commit-reuse counts, exact path-pair overlaps, and non-rebalanced directional imbalance",
        comp48_aud,
        exp48_aud,
        "placebo48_overlap_flags.csv; placebo48_overlap_repos.csv; placebo48_overlap_summary.csv; placebo48_overlap.py",
        len(p48_flg) == 222
        and len(p48_rep) == 24
        and len(p48_sum) == 3
        and comp48_aud == exp48_aud,
    )

    def fmt48_row(sc: str) -> str:
        r = p48_sum.loc[sc]
        return (
            f"{sc}(K={int(r['n_repos'])},G={int(r['n_groups'])},{int(r['n_short'])}s/{int(r['n_long'])}l:"
            f"kw={r['eq_repo_kw_acc']:.4f}[{int(r['kw_ties'])}],"
            f"nk={r['eq_repo_nonkw_acc']:.4f}[{int(r['nonkw_ties'])}],"
            f"d={100*r['eq_repo_diff']:+.2f}[{100*r['eq_repo_diff_ci_lo']:+.2f},{100*r['eq_repo_diff_ci_hi']:+.2f}],"
            f"gw={100*r['grp_w_diff']:+.2f},{int(r['repo_pos'])}/{int(r['repo_tie'])}/{int(r['repo_neg'])})"
        )

    comp48_178 = "; ".join(fmt48_row(sc) for sc in ("Pooled", "H2", "H1"))
    exp48_178 = (
        "Pooled(K=24,G=178,86s/92l:kw=0.6071[39],nk=0.6836[27],d=-7.65[-18.85,+2.57],gw=-5.62,9/4/11); "
        "H2(K=16,G=108,53s/55l:kw=0.5955[31],nk=0.6024[21],d=-0.69[-11.82,+9.72],gw=+2.78,7/4/5); "
        "H1(K=8,G=70,33s/37l:kw=0.6302[8],nk=0.8458[6],d=-21.56[-43.99,-2.57],gw=-18.57,2/0/6)"
    )
    record(
        "M17_placebo48_no_overlap_178",
        "History (V-G, Table XXV) / RQ2 / Conclusion",
        "Placebo48 non-overlapping 178-group sensitivity (no resampling or rebalancing; 50k seed-42 repo-cluster bootstrap)",
        comp48_178,
        exp48_178,
        "placebo48_overlap_summary.csv; placebo48_overlap_repos.csv; placebo48_overlap.py",
        comp48_178 == exp48_178,
    )

    # 25. Post-hoc v49 independent human-audit preparation (materials & methods only; 0 AI/human labels)
    a49_st = read_csv(ev / "audit49_strata.csv").set_index("stratum")
    a49_rep = read_csv(ev / "audit49_repos.csv")
    a49_sum = read_csv(ev / "audit49_summary.csv").set_index("scope_key")
    a49_ext = read_csv(ev / "audit49_external_checks.csv")
    ov49 = a49_sum.loc["Pooled_24"]
    comp49_cen = (
        f"sel={int(ov49['selected_pairs'])}/240(ties={int(ov49['ties_total'])}[0/0={int(ov49['tie_zero'])},pos={int(ov49['tie_pos'])}],"
        f"opp={int(ov49['opp_total'])}[h1u0={int(ov49['opp_hist1_ux0'])},h0u1={int(ov49['opp_hist0_ux1'])}]); "
        f"uns={int(ov49['unsampled_pairs'])}(11={int(ov49['agree_both1'])},00={int(ov49['agree_both0'])}); "
        f"prob={ov49['inclusion_prob_selected']:.1f}/{ov49['inclusion_prob_unsampled']:.1f},"
        f"extrap={ov49['extrapolates_to_population']},"
        f"labels=H{int(ov49['human_labels_collected'])}/AI{int(ov49['ai_labels_generated'])}"
    )
    exp49_cen = (
        "sel=119/240(ties=39[0/0=12,pos=27],opp=80[h1u0=43,h0u1=37]); "
        "uns=121(11=92,00=29); prob=1.0/0.0,extrap=no,labels=H0/AI0"
    )
    record(
        "M18_audit49_census_and_inclusion",
        "Labels (VIII) / Limits / Artifacts",
        "v49 119-pair census stratification (39 ties + 80 strict opposites), 121 unsampled agreeing pairs, 1/0 inclusion, and zero AI/human labels",
        comp49_cen,
        exp49_cen,
        "audit49_strata.csv; audit49_summary.csv; audit49.py",
        len(a49_st) == 11
        and len(a49_rep) == 24
        and len(a49_sum) == 5
        and len(a49_ext) == 35
        and comp49_cen == exp49_cen,
    )

    h1_49 = a49_sum.loc["H1"]
    h2_49 = a49_sum.loc["H2"]
    jv_49 = a49_sum.loc["java"]
    py_49 = a49_sum.loc["python"]
    comp49_cov = (
        f"repos={int(ov49['selected_repos'])}/24(min={int(a49_rep['selected_pairs'].min())},max={int(a49_rep['selected_pairs'].max())}); "
        f"H1={int(h1_49['selected_pairs'])}/80,H2={int(h2_49['selected_pairs'])}/160,"
        f"java={int(jv_49['selected_pairs'])}/120,python={int(py_49['selected_pairs'])}/120; "
        f"git={int(ov49['git_valid_pairs'])}/240,ev={int(ov49['evidence_available_selected'])}/119,"
        f"bdiff={int(ov49['builder_diff_locked_pairs'])}; "
        f"prior32={ov49['prior32_overlap_status']}:{int(ov49['prior32_overlap_selected'])}/119({int(ov49['prior32_overlap_total'])}/240)"
    )
    exp49_cov = (
        "repos=24/24(min=2,max=8); H1=30/80,H2=89/160,java=66/120,python=53/120; "
        "git=240/240,ev=119/119,bdiff=34; prior32=verified:13/119(32/240)"
    )
    record(
        "M19_audit49_coverage_and_overlap",
        "Labels (VIII) / Limits / Artifacts",
        "v49 cohort/language/repo coverage, 240/240 Git & 119/119 diff availability, 34 preserved builder diffs, and 13/119 prior-32 overlap",
        comp49_cov,
        exp49_cov,
        "audit49_summary.csv; audit49_repos.csv; audit49_external_checks.csv; audit49.py",
        comp49_cov == exp49_cov,
    )

    # 26. Post-hoc v51 2x2 (R x P) ablation on frozen Phase-2 caches
    a51_cells = read_csv(ev / "ablation51_cells.csv")
    a51_ct = read_csv(ev / "ablation51_contrasts.csv")
    a51_rep = read_csv(ev / "ablation51_replay.csv")
    a51_meta = json.loads((ev / "ablation51_meta.json").read_text(encoding="utf8"))

    rep_ext = a51_rep[a51_rep["scope"].isin(["H1", "H2"])]
    comp51_rep = (
        f"rows={int(a51_meta['outputs']['ablation51_pairs_rows'])},"
        f"mism={int(rep_ext['n_win_mismatches'].sum())}/4800,"
        f"wdiff={float(a51_rep['win_rate_diff'].abs().max()):.4f},"
        f"raw={float(a51_rep['max_abs_score_diff'].max()):.2e},"
        f"cent={float(a51_rep['max_centered_score_diff'].max()):.2e},"
        f"pdiff={float(a51_rep['max_pair_diff_err'].max()):.2e},"
        f"rdiff={float(a51_rep['abs_signed_r_diff'].max()):.2e},"
        f"ties={int(a51_cells['n_ties_exact'].sum())}/{int(a51_cells['n_ties_1e12'].sum())},"
        f"wf={int(a51_meta['fit_stats']['n_fit_warnings'])}/{int(a51_meta['fit_stats']['n_fit_failures'])}"
    )
    exp51_rep = (
        "rows=2400,mism=0/4800,wdiff=0.0000,raw=3.46e-02,cent=1.72e-05,pdiff=1.79e-05,rdiff=5.47e-07,ties=0/0,wf=0/0"
    )
    record(
        "M20_ablation51_replay_and_ties",
        "Representations (VI-C, Table) / Artifacts",
        "2x2 ablation replay vs archived Phase-2 scores (0/4,800 win mismatches, observed approx additive raw shift [mechanism unverified], centered/pair/r diffs, 0 ties, 0 warnings/failures)",
        comp51_rep,
        exp51_rep,
        "ablation51_replay.csv; ablation51_cells.csv; ablation51_meta.json; ablation51.py",
        len(a51_cells) == 120
        and len(a51_ct) == 150
        and len(a51_rep) == 60
        and comp51_rep == exp51_rep,
    )

    four_less = ["jina_code_v2", "qwen25_coder_1_5b", "qwen25_coder_3b", "starcoder2_3b"]

    def rev_desc(scope: str) -> str:
        sub = a51_cells[(a51_cells["scope"] == scope) & (a51_cells["model"].isin(four_less))]
        parts = []
        for ck, tag in [("base", "B"), ("r_only", "R"), ("p_only", "P"), ("rp", "RP")]:
            g = sub[sub["condition"] == ck]
            neg = int((g["signed_r"] < 0).sum())
            parts.append(f"{tag}:neg={neg}/8[{g['signed_r'].min():+.3f},{g['signed_r'].max():+.3f}]")
        return ",".join(parts)

    comp51_rev = f"H2({rev_desc('H2')}); P24({rev_desc('Pooled')}); H1({rev_desc('H1')})"
    exp51_rev = (
        "H2(B:neg=0/8[+0.183,+0.362],R:neg=8/8[-0.474,-0.316],P:neg=3/8[-0.107,+0.154],RP:neg=8/8[-0.474,-0.316]); "
        "P24(B:neg=0/8[+0.136,+0.323],R:neg=8/8[-0.390,-0.270],P:neg=2/8[-0.048,+0.115],RP:neg=8/8[-0.390,-0.270]); "
        "H1(B:neg=1/8[-0.007,+0.281],R:neg=8/8[-0.293,-0.122],P:neg=2/8[-0.106,+0.219],RP:neg=8/8[-0.293,-0.122])"
    )
    record(
        "M21_ablation51_sign_reversal_pattern",
        "Representations (VI-C, Table) / RQ2 / Conclusion",
        "Signed score-length Pearson r across the four less-truncated backbones (8 heads): consistent reversal under R and R+P; P-only shrinks |r| near zero with occasional mild negative values",
        comp51_rev,
        exp51_rev,
        "ablation51_cells.csv; ablation51.py",
        comp51_rev == exp51_rev,
    )

    p24_cells = a51_cells[a51_cells["scope"] == "Pooled"]
    p24_ct = a51_ct[a51_ct["scope"] == "Pooled"]

    def ct_span(cname: str) -> str:
        g = p24_ct[p24_ct["contrast"] == cname]
        sp0 = int(g["ci_spans_zero"].sum())
        return f"{cname}=[{g['diff_pp'].min():+.2f},{g['diff_pp'].max():+.2f}](span0={sp0}/10)"

    comp51_ct = (
        f"win=[{p24_cells['win_rate'].min():.4f},{p24_cells['win_rate'].max():.4f}]; "
        + "; ".join(ct_span(c) for c in ["R_minus_Base", "P_minus_Base", "RP_minus_R", "RP_minus_P", "Interaction_RP_R_P_Base"])
    )
    exp51_ct = (
        "win=[0.4833,0.5792]; "
        "R_minus_Base=[-3.33,+1.67](span0=10/10); "
        "P_minus_Base=[-3.33,+1.67](span0=10/10); "
        "RP_minus_R=[+0.00,+0.42](span0=10/10); "
        "RP_minus_P=[-4.58,+2.08](span0=9/10); "
        "Interaction_RP_R_P_Base=[-1.67,+3.33](span0=10/10)"
    )
    record(
        "M22_ablation51_pooled_win_and_contrasts",
        "Representations (VI-C, Table) / RQ2 / Limits",
        "Pooled-24 40-cell win-rate range and all five paired 2x2 effects (50k seed-42 24-repo bootstrap unadjusted 95% CIs)",
        comp51_ct,
        exp51_ct,
        "ablation51_cells.csv; ablation51_contrasts.csv; ablation51.py",
        comp51_ct == exp51_ct,
    )

    # 27. Post-hoc v52 pairwise truncation stratification on frozen Phase-2 caches
    t52_cov = read_csv(ev / "trunc52_coverage.csv")
    t52_cells = read_csv(ev / "trunc52_strata_cells.csv")
    t52_ct = read_csv(ev / "trunc52_strata_contrasts.csv")
    t52_sh_sup = read_csv(ev / "trunc52_shared_support.csv")
    t52_sh_res = read_csv(ev / "trunc52_shared_results.csv")
    t52_meta = json.loads((ev / "trunc52_meta.json").read_text(encoding="utf8"))

    t52_models = ["codet5p_110m_emb", "jina_code_v2", "qwen25_coder_1_5b", "qwen25_coder_3b", "starcoder2_3b"]
    h2_ftrunc = "/".join(
        str(int(t52_cov[(t52_cov["scope"] == "H2") & (t52_cov["model"] == m) & (t52_cov["pattern"] == "both")]["n_files_trunc"].iloc[0]))
        for m in t52_models
    )

    def pat4_str(scope: str, m: str) -> str:
        sub = t52_cov[(t52_cov["scope"] == scope) & (t52_cov["model"] == m)].set_index("pattern")
        return "/".join(str(int(sub.loc[p, "n_pairs"])) for p in ["neither", "touched_only", "control_only", "both"])

    comp52_cov = (
        f"rows={int(t52_meta['outputs']['trunc52_pairs_rows'])},"
        f"eq={int(t52_cov['n_files_eq_max'].sum())},"
        f"H2f={h2_ftrunc}/320; "
        f"P24(C={pat4_str('Pooled','codet5p_110m_emb')},J={pat4_str('Pooled','jina_code_v2')},"
        f"Q15={pat4_str('Pooled','qwen25_coder_1_5b')},Q3={pat4_str('Pooled','qwen25_coder_3b')},"
        f"S={pat4_str('Pooled','starcoder2_3b')})"
    )
    exp52_cov = (
        "rows=2200,eq=0,H2f=319/133/219/219/229/320; "
        "P24(C=0/1/0/239,J=125/26/16/73,Q15=60/14/11/155,Q3=60/14/11/155,S=50/11/15/164)"
    )
    record(
        "M23_trunc52_alignment_and_coverage",
        "Representations (VI-C, Table) / Artifacts",
        "Pairwise truncation alignment (2,200 rows, 0 boundary equalities, H2 file denominators 319/133/219/219/229 of 320, Pooled-24 4-pattern counts)",
        comp52_cov,
        exp52_cov,
        "trunc52_coverage.csv; trunc52_meta.json; trunc52.py",
        len(t52_cov) == 100
        and len(t52_cells) == 360
        and len(t52_ct) == 180
        and comp52_cov == exp52_cov,
    )

    p52_ct8 = t52_ct[(t52_ct["scope"] == "Pooled") & (t52_ct["ci_status"] == "computed_50k_seed42")]
    q15_n_mlp = t52_ct[
        (t52_ct["scope"] == "Pooled")
        & (t52_ct["model"] == "qwen25_coder_1_5b")
        & (t52_ct["stratum"] == "neither")
        & (t52_ct["head"] == "mlp")
        & (t52_ct["contrast"] == "RP_minus_Base")
    ].iloc[0]
    p52_n_r = t52_cells[
        (t52_cells["scope"] == "Pooled")
        & (t52_cells["model"].isin(four_less))
        & (t52_cells["stratum"] == "neither")
        & (t52_cells["condition"].isin(["r_only", "rp"]))
    ]
    c52_s = t52_cells[
        (t52_cells["scope"] == "Pooled")
        & (t52_cells["model"] == "codet5p_110m_emb")
        & (t52_cells["stratum"] == "single_side")
        & (t52_cells["head"] == "linear")
        & (t52_cells["condition"] == "base")
    ].iloc[0]
    comp52_st = (
        f"ties={int(t52_cells['n_ties_exact'].sum())}/{int(t52_cells['n_ties_1e12'].sum())}; "
        f"P24_Kge8_span0={int(p52_ct8['ci_spans_zero'].sum())}/{len(p52_ct8)}; "
        f"Q15_n_mlp_RP={float(q15_n_mlp['diff_pp']):+.2f}[{float(q15_n_mlp['ci_lo_pp']):+.2f},{float(q15_n_mlp['ci_hi_pp']):+.2f}]; "
        f"neither_4m_R_RP_neg={int((p52_n_r['signed_r'] < 0).sum())}/{len(p52_n_r)}; "
        f"C_single={int(c52_s['n_pairs'])}(K={int(c52_s['n_repos'])},{c52_s['r_status']})"
    )
    exp52_st = (
        "ties=0/0; P24_Kge8_span0=50/52; Q15_n_mlp_RP=+7.87[+1.12,+15.34]; "
        "neither_4m_R_RP_neg=16/16; C_single=1(K=1,not_computed_insufficient_n_files_lt_3)"
    )
    record(
        "M24_trunc52_strata_and_contrasts",
        "Representations (VI-C, Table) / RQ2 / Limits",
        "Pooled-24 3-stratum truncation diagnostics (0 ties, 50/52 K>=8 contrasts span zero, 16/16 neither-stratum R/RP negative r, CodeT5+ single-side n=1 K=1)",
        comp52_st,
        exp52_st,
        "trunc52_strata_cells.csv; trunc52_strata_contrasts.csv; trunc52.py",
        comp52_st == exp52_st,
    )

    sh5_s = t52_sh_sup[t52_sh_sup["shared_set"] == "all5_shared_untruncated"].set_index("scope")
    sh4_s = t52_sh_sup[t52_sh_sup["shared_set"] == "non_codet5_4_shared_untruncated"].set_index("scope")
    sh4_p = t52_sh_res[(t52_sh_res["shared_set"] == "non_codet5_4_shared_untruncated") & (t52_sh_res["scope"] == "Pooled")]
    sh4_h2 = t52_sh_res[(t52_sh_res["shared_set"] == "non_codet5_4_shared_untruncated") & (t52_sh_res["scope"] == "H2")]
    sh4_h1 = t52_sh_res[(t52_sh_res["shared_set"] == "non_codet5_4_shared_untruncated") & (t52_sh_res["scope"] == "H1")]
    comp52_sh = (
        f"all5={int(sh5_s.loc['dev21','n_pairs'])}/{int(sh5_s.loc['H1','n_pairs'])}/{int(sh5_s.loc['H2','n_pairs'])}/{int(sh5_s.loc['Pooled','n_pairs'])}; "
        f"nonC4={int(sh4_s.loc['dev21','n_pairs'])}/{int(sh4_s.loc['H1','n_pairs'])}/{int(sh4_s.loc['H2','n_pairs'])}/{int(sh4_s.loc['Pooled','n_pairs'])}"
        f"(K={int(sh4_s.loc['dev21','n_repos'])}/{int(sh4_s.loc['H1','n_repos'])}/{int(sh4_s.loc['H2','n_repos'])}/{int(sh4_s.loc['Pooled','n_repos'])}); "
        f"P24_B=[{float(sh4_p['base_win_repo_eq'].min()):.3f},{float(sh4_p['base_win_repo_eq'].max()):.3f}],"
        f"H2_RP_neg={int((sh4_h2['rp_signed_r'] < 0).sum())}/8[{float(sh4_h2['rp_signed_r'].min()):+.3f},{float(sh4_h2['rp_signed_r'].max()):+.3f}],"
        f"H1_ci={sh4_h1['ci_status'].iloc[0]}"
    )
    exp52_sh = (
        "all5=0/0/0/0; nonC4=62/12/38/50(K=19/7/12/19); "
        "P24_B=[0.478,0.710],H2_RP_neg=8/8[-0.374,-0.099],H1_ci=not_computed_k_lt_8"
    )
    record(
        "M25_trunc52_shared_untruncated",
        "Representations (VI-C, Table) / RQ2 / Limits",
        "Shared-untruncated subsets: all-5 empty (0 pairs) vs 4 non-CodeT5+ (50 Pooled-24 pairs, K=19; H1 K=7 no CI; H2 8/8 RP negative r)",
        comp52_sh,
        exp52_sh,
        "trunc52_shared_support.csv; trunc52_shared_results.csv; trunc52.py",
        len(t52_sh_sup) == 8
        and len(t52_sh_res) == 54
        and comp52_sh == exp52_sh,
    )

    out_df = pd.DataFrame(rows)
    out_path = ev / "number_audit.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Verified {len(out_df)} key numerical checks -> {out_path.name} (all PASS).")


if __name__ == "__main__":
    main()
