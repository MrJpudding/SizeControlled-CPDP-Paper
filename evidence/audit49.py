"""Strictly offline verifier and coverage-ledger builder for the v49 audit prep.

Reads ONLY bundled sanitized tables:
  - src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv
  - src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv
  - history39_pairs.csv
  - inputs/phase3/pair_scores_pooled24_astra.csv
  - inputs/phase3/pair_scores_pooled24_claude.csv
  - audit49_external_checks.csv

ZERO Git access, ZERO subprocess imports, ZERO network access, ZERO sklearn
imports, ZERO external path access, ZERO AI-generated labels or simulated
annotations.

Rebuilds:
  - audit49_strata.csv
  - audit49_repos.csv
  - audit49_summary.csv

Run from source/evidence/:
    python -X utf8 -B audit49.py
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

STRATUM_ORDER = [
    "tie_zero",
    "tie_pos",
    "opp_hist1_ux0",
    "opp_hist0_ux1",
    "agree_both1",
    "agree_both0",
]
SELECTED_STRATA = {"tie_zero", "tie_pos", "opp_hist1_ux0", "opp_hist0_ux1"}


def classify_stratum(cb: int, cc: int, hist: float, ux: float) -> str:
    if cb == cc:
        assert hist == 0.5
        return "tie_zero" if cb == 0 else "tie_pos"
    if cb > cc:
        assert hist == 1.0 and ux in (0.0, 1.0)
        return "opp_hist1_ux0" if ux == 0.0 else "agree_both1"
    assert cb < cc and hist == 0.0 and ux in (0.0, 1.0)
    return "opp_hist0_ux1" if ux == 1.0 else "agree_both0"


def verify_pure_python(
    master: pd.DataFrame,
    ext_chk: pd.DataFrame,
    strata_df: pd.DataFrame,
    repos_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> None:
    """Independent pure-Python cross-check of all counts, shares, and inclusions."""
    recs = master.to_dict(orient="records")
    assert len(recs) == 240
    by_stratum: dict[str, list[dict[str, object]]] = {s: [] for s in STRATUM_ORDER}
    by_repo: dict[str, list[dict[str, object]]] = {}
    for r in recs:
        cb, cc = int(r["cb"]), int(r["cc"])
        h, u = float(r["hist"]), float(r["linear_base"])
        st = classify_stratum(cb, cc, h, u)
        assert st == r["stratum"]
        sel = 1 if st in SELECTED_STRATA else 0
        assert sel == int(r["selected"])
        by_stratum[st].append(r)
        by_repo.setdefault(str(r["repo"]), []).append(r)

    assert len(by_stratum["tie_zero"]) == 12
    assert len(by_stratum["tie_pos"]) == 27
    assert len(by_stratum["opp_hist1_ux0"]) == 43
    assert len(by_stratum["opp_hist0_ux1"]) == 37
    assert len(by_stratum["agree_both1"]) == 92
    assert len(by_stratum["agree_both0"]) == 29
    assert sum(len(by_stratum[s]) for s in SELECTED_STRATA) == 119
    assert len(by_stratum["agree_both1"]) + len(by_stratum["agree_both0"]) == 121
    assert len(by_repo) == 24 and all(len(v) == 10 for v in by_repo.values())

    ext_idx = ext_chk.set_index(["scope_type", "scope_key"])
    for row in repos_df.itertuples(index=False):
        sub = by_repo[str(row.repo)]
        sel_n = sum(int(x["selected"]) for x in sub)
        assert sel_n == int(row.selected_pairs)
        assert 10 - sel_n == int(row.unsampled_pairs)
        assert abs(sel_n / 10.0 - float(row.selected_share)) < 1e-15
        er = ext_idx.loc[("repo", str(row.repo))]
        assert int(er["selected_pairs"]) == sel_n
        assert int(er["total_pairs"]) == 10
        assert int(er["builder_diff_locked_pairs"]) == sum(int(x["builder_diff_locked"]) for x in sub)

    for row in strata_df.itertuples(index=False):
        if row.stratum in by_stratum:
            sub = by_stratum[str(row.stratum)]
            assert len(sub) == int(row.n_pairs)
            assert abs(len(sub) / 240.0 - float(row.share_of_240)) < 1e-15
            exp_prob = "1.0" if row.stratum in SELECTED_STRATA else "0.0"
            assert str(row.inclusion_prob) == exp_prob

    # Check summary totals against sum of repo rows
    ov = summary_df[summary_df["scope_key"] == "Pooled_24"].iloc[0]
    assert int(ov["total_pairs"]) == 240
    assert int(ov["selected_pairs"]) == int(repos_df["selected_pairs"].sum()) == 119
    assert int(ov["unsampled_pairs"]) == int(repos_df["unsampled_pairs"].sum()) == 121
    assert int(ov["prior32_overlap_selected"]) == int(repos_df["prior32_overlap_selected"].sum()) == 13
    assert int(ov["prior32_overlap_total"]) == int(repos_df["prior32_overlap_total"].sum()) == 32
    assert int(ov["human_labels_collected"]) == 0
    assert int(ov["ai_labels_generated"]) == 0


def main() -> None:
    ev = Path(__file__).resolve().parent

    h1 = pd.read_csv(
        ev / "src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv",
        float_precision="round_trip",
    )
    h2 = pd.read_csv(
        ev / "src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv",
        float_precision="round_trip",
    )
    h1["cohort"] = "H1"
    h2["cohort"] = "H2"
    w = pd.concat([h1, h2], ignore_index=True)
    assert len(h1) == 80 and len(h2) == 160 and len(w) == 240
    assert w["pair_id"].is_unique

    h39 = pd.read_csv(ev / "history39_pairs.csv", float_precision="round_trip").set_index("pair_id").loc[w["pair_id"]].reset_index()
    astra = pd.read_csv(ev / "inputs/phase3/pair_scores_pooled24_astra.csv", float_precision="round_trip").set_index("pair_id").loc[w["pair_id"]].reset_index()
    claude = pd.read_csv(ev / "inputs/phase3/pair_scores_pooled24_claude.csv", float_precision="round_trip").set_index("pair_id").loc[w["pair_id"]].reset_index()

    # Mandatory cross-validation against bundled history39_pairs & phase3 tables
    assert (w["repo"] == h39["repo"]).all()
    assert (w["cohort"] == h39["cohort"]).all()
    assert (w["cb"] == h39["locked_cb"]).all()
    assert (w["cc"] == h39["locked_cc"]).all()
    assert (w["hist"] == h39["locked_hist"]).all()
    for ph3 in (astra, claude):
        assert (w["repo"] == ph3["repo"]).all()
        assert (w["cb"] == ph3["cb"]).all()
        assert (w["cc"] == ph3["cc"]).all()
        assert (w["hist"] == ph3["hist"]).all()
        assert (w["linear_base"] == ph3["linear_base"]).all()
    assert (astra["language"].str.lower() == claude["language"].str.lower()).all()

    w["language"] = astra["language"].str.lower()
    w["builder_diff_locked"] = h39["builder_diff_locked"].astype(int)
    w["stratum"] = [
        classify_stratum(int(r.cb), int(r.cc), float(r.hist), float(r.linear_base))
        for r in w.itertuples(index=False)
    ]
    w["selected"] = w["stratum"].isin(SELECTED_STRATA).astype(int)

    ext_chk = pd.read_csv(ev / "audit49_external_checks.csv")
    assert len(ext_chk) == 35  # 1 overall + 2 cohort + 2 language + 6 stratum + 24 repo
    assert not ext_chk.isna().any().any()
    ext_idx = ext_chk.set_index(["scope_type", "scope_key"])

    # 1. Build audit49_strata.csv
    strata_rows: list[dict[str, object]] = []

    def add_stratum_row(
        key: str,
        label: str,
        sub: pd.DataFrame,
        inc_prob: str,
        ext_keys: list[tuple[str, str]],
    ) -> None:
        ev_rows = [ext_idx.loc[k] for k in ext_keys]
        git_valid = sum(int(x["git_valid_pairs"]) for x in ev_rows)
        ev_avail = sum(int(x["evidence_available_selected"]) for x in ev_rows)
        ev_unavail = sum(int(x["evidence_unavailable_selected"]) for x in ev_rows)
        b_diff = sum(int(x["builder_diff_locked_pairs"]) for x in ev_rows)
        statuses = {str(x["prior32_overlap_status"]) for x in ev_rows}
        ov_status = "verified" if statuses == {"verified"} else "unknown"
        ov_n = sum(int(x["prior32_overlap_total"]) for x in ev_rows) if ov_status == "verified" else -1
        assert b_diff == int(sub["builder_diff_locked"].sum()), f"builder_diff mismatch on {key}"
        strata_rows.append(
            {
                "stratum": key,
                "description": label,
                "inclusion_prob": inc_prob,
                "extrapolates_to_240": "no",
                "n_pairs": int(len(sub)),
                "share_of_240": len(sub) / 240.0,
                "h1_n": int((sub["cohort"] == "H1").sum()),
                "h2_n": int((sub["cohort"] == "H2").sum()),
                "java_n": int((sub["language"] == "java").sum()),
                "python_n": int((sub["language"] == "python").sum()),
                "n_repos": int(sub["repo"].nunique()),
                "git_valid_n": git_valid,
                "evidence_available_n": ev_avail,
                "evidence_unavailable_n": ev_unavail,
                "builder_diff_locked_n": b_diff,
                "prior32_overlap_status": ov_status,
                "prior32_overlap_n": ov_n,
            }
        )

    stratum_labels = {
        "tie_zero": "Locked history tie 0/0 (cb=cc=0, hist=0.5)",
        "tie_pos": "Locked history positive tie (cb=cc>0, hist=0.5)",
        "opp_hist1_ux0": "Strict opposite: history=1, UniXcoder linear_base=0",
        "opp_hist0_ux1": "Strict opposite: history=0, UniXcoder linear_base=1",
        "agree_both1": "Unsampled agreeing: history=1, UniXcoder linear_base=1",
        "agree_both0": "Unsampled agreeing: history=0, UniXcoder linear_base=0",
    }
    for st in STRATUM_ORDER:
        add_stratum_row(
            st,
            stratum_labels[st],
            w[w["stratum"] == st],
            "1.0" if st in SELECTED_STRATA else "0.0",
            [("stratum", st)],
        )
    add_stratum_row(
        "subtotal_ties_39",
        "Subtotal: all locked history ties (0/0 + positive)",
        w[w["stratum"].isin(["tie_zero", "tie_pos"])],
        "1.0",
        [("stratum", "tie_zero"), ("stratum", "tie_pos")],
    )
    add_stratum_row(
        "subtotal_strict_opposite_80",
        "Subtotal: all strict history vs UniXcoder opposites",
        w[w["stratum"].isin(["opp_hist1_ux0", "opp_hist0_ux1"])],
        "1.0",
        [("stratum", "opp_hist1_ux0"), ("stratum", "opp_hist0_ux1")],
    )
    add_stratum_row(
        "subtotal_selected_119",
        "Census total: included strata (ties + strict opposites)",
        w[w["selected"] == 1],
        "1.0",
        [("stratum", s) for s in ["tie_zero", "tie_pos", "opp_hist1_ux0", "opp_hist0_ux1"]],
    )
    add_stratum_row(
        "subtotal_unsampled_121",
        "Unsampled total: agreeing non-tie strata (not audited)",
        w[w["selected"] == 0],
        "0.0",
        [("stratum", "agree_both1"), ("stratum", "agree_both0")],
    )
    add_stratum_row(
        "total_all_240",
        "All locked modern pairs (24 repos x 10 pairs)",
        w,
        "mixed_1_or_0",
        [("overall", "Pooled_24")],
    )
    strata_df = pd.DataFrame(strata_rows)

    # 2. Build audit49_repos.csv
    repo_rows: list[dict[str, object]] = []
    for (coh, lg, repo_name), g in w.groupby(["cohort", "language", "repo"], sort=True):
        er = ext_idx.loc[("repo", str(repo_name))]
        sel_n = int(g["selected"].sum())
        uns_n = int((g["selected"] == 0).sum())
        assert int(er["total_pairs"]) == len(g) == 10
        assert int(er["selected_pairs"]) == sel_n
        assert int(er["unsampled_pairs"]) == uns_n
        assert int(er["builder_diff_locked_pairs"]) == int(g["builder_diff_locked"].sum())
        repo_rows.append(
            {
                "repo": str(repo_name),
                "cohort": str(coh),
                "language": str(lg),
                "total_pairs": int(len(g)),
                "selected_pairs": sel_n,
                "unsampled_pairs": uns_n,
                "selected_share": sel_n / len(g),
                "tie_zero": int((g["stratum"] == "tie_zero").sum()),
                "tie_pos": int((g["stratum"] == "tie_pos").sum()),
                "opp_hist1_ux0": int((g["stratum"] == "opp_hist1_ux0").sum()),
                "opp_hist0_ux1": int((g["stratum"] == "opp_hist0_ux1").sum()),
                "agree_both1": int((g["stratum"] == "agree_both1").sum()),
                "agree_both0": int((g["stratum"] == "agree_both0").sum()),
                "git_valid_pairs": int(er["git_valid_pairs"]),
                "clean_unchanged_pairs": int(er["clean_unchanged_pairs"]),
                "evidence_available_selected": int(er["evidence_available_selected"]),
                "evidence_unavailable_selected": int(er["evidence_unavailable_selected"]),
                "builder_diff_locked_pairs": int(er["builder_diff_locked_pairs"]),
                "prior32_overlap_status": str(er["prior32_overlap_status"]),
                "prior32_overlap_total": int(er["prior32_overlap_total"]),
                "prior32_overlap_selected": int(er["prior32_overlap_selected"]),
                "prior32_overlap_unsampled": int(er["prior32_overlap_unsampled"]),
            }
        )
    repos_df = pd.DataFrame(repo_rows)
    assert len(repos_df) == 24

    # 3. Build audit49_summary.csv
    sum_rows: list[dict[str, object]] = []
    for scope_type, scope_key, sub in [
        ("overall", "Pooled_24", w),
        ("cohort", "H1", w[w["cohort"] == "H1"]),
        ("cohort", "H2", w[w["cohort"] == "H2"]),
        ("language", "java", w[w["language"] == "java"]),
        ("language", "python", w[w["language"] == "python"]),
    ]:
        er = ext_idx.loc[(scope_type, scope_key)]
        sel_n = int(sub["selected"].sum())
        uns_n = int((sub["selected"] == 0).sum())
        assert int(er["total_pairs"]) == len(sub)
        assert int(er["selected_pairs"]) == sel_n
        assert int(er["unsampled_pairs"]) == uns_n
        assert int(er["builder_diff_locked_pairs"]) == int(sub["builder_diff_locked"].sum())
        t0 = int((sub["stratum"] == "tie_zero").sum())
        tp = int((sub["stratum"] == "tie_pos").sum())
        o10 = int((sub["stratum"] == "opp_hist1_ux0").sum())
        o01 = int((sub["stratum"] == "opp_hist0_ux1").sum())
        a11 = int((sub["stratum"] == "agree_both1").sum())
        a00 = int((sub["stratum"] == "agree_both0").sum())
        sum_rows.append(
            {
                "scope_type": scope_type,
                "scope_key": scope_key,
                "n_repos": int(sub["repo"].nunique()),
                "selected_repos": int(sub.loc[sub["selected"] == 1, "repo"].nunique()),
                "total_pairs": int(len(sub)),
                "selected_pairs": sel_n,
                "unsampled_pairs": uns_n,
                "selected_share": sel_n / len(sub),
                "tie_zero": t0,
                "tie_pos": tp,
                "ties_total": t0 + tp,
                "opp_hist1_ux0": o10,
                "opp_hist0_ux1": o01,
                "opp_total": o10 + o01,
                "agree_both1": a11,
                "agree_both0": a00,
                "inclusion_prob_selected": 1.0,
                "inclusion_prob_unsampled": 0.0,
                "extrapolates_to_population": "no",
                "crossval_h39_phase3_ok": 1,
                "git_valid_pairs": int(er["git_valid_pairs"]),
                "clean_unchanged_pairs": int(er["clean_unchanged_pairs"]),
                "evidence_available_selected": int(er["evidence_available_selected"]),
                "evidence_unavailable_selected": int(er["evidence_unavailable_selected"]),
                "builder_diff_locked_pairs": int(er["builder_diff_locked_pairs"]),
                "prior32_overlap_status": str(er["prior32_overlap_status"]),
                "prior32_overlap_total": int(er["prior32_overlap_total"]),
                "prior32_overlap_selected": int(er["prior32_overlap_selected"]),
                "prior32_overlap_unsampled": int(er["prior32_overlap_unsampled"]),
                "human_labels_collected": 0,
                "ai_labels_generated": 0,
            }
        )
    summary_df = pd.DataFrame(sum_rows)

    verify_pure_python(w, ext_chk, strata_df, repos_df, summary_df)

    strata_df.to_csv(ev / "audit49_strata.csv", index=False)
    repos_df.to_csv(ev / "audit49_repos.csv", index=False)
    summary_df.to_csv(ev / "audit49_summary.csv", index=False)

    ov = summary_df[summary_df["scope_key"] == "Pooled_24"].iloc[0]
    print(
        f"Verified v49 offline audit prep: census={int(ov['selected_pairs'])}/240 "
        f"(ties={int(ov['ties_total'])} [0/0={int(ov['tie_zero'])}, pos={int(ov['tie_pos'])}], "
        f"opp={int(ov['opp_total'])} [h1u0={int(ov['opp_hist1_ux0'])}, h0u1={int(ov['opp_hist0_ux1'])}], "
        f"unsampled={int(ov['unsampled_pairs'])} [11={int(ov['agree_both1'])}, 00={int(ov['agree_both0'])}]), "
        f"repos={int(ov['selected_repos'])}/24, git_valid={int(ov['git_valid_pairs'])}/240, "
        f"ev_avail={int(ov['evidence_available_selected'])}/119, "
        f"prior32_overlap={int(ov['prior32_overlap_selected'])}/119 ({int(ov['prior32_overlap_total'])}/240), "
        f"human_labels=0, ai_labels=0."
    )


if __name__ == "__main__":
    main()
