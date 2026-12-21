"""Post-hoc position-bias and order-stability audit for pairwise LLM judges (v31).

Addresses Gemini I-12 and Claude P1-12 as a post-hoc descriptive audit without
altering primary metrics, missing-direction policies, or historical summaries.

Standalone, deterministic, read-only over packaged pairwise scores.
Run from source/evidence/:
    python -X utf8 -B order31.py

Inputs (read-only):
  - ../prompts.txt
  - src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv
  - src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv
  - inputs/phase3/pair_scores_pooled24_astra.csv
  - inputs/phase3/pair_scores_pooled24_claude.csv
  - inputs/r/03_p5_remediation/step2_holdout2/eval/holdout2_all_pair_scores.csv

Outputs:
  - order31_summary.csv
  - order31_pairs.csv
  - ../generated/order31.tex
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def read_indexed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, float_precision="round_trip").set_index("pair_id")
    assert df.index.is_unique, f"Duplicate pair_id in {path}"
    return df


def wins(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series | float = 50.0) -> np.ndarray:
    return 0.5 + 0.5 * np.sign(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))


def cluster_ratio_boot_ci(
    values: np.ndarray,
    repos: np.ndarray,
    seed: int = 42,
    reps: int = 50000,
) -> tuple[float, float, float, int]:
    """Paired within-pair cluster ratio bootstrap over repositories.

    Handles unequal complete-pair counts per repository without treating the
    two prompt directions of a pair as independent samples.
    """
    df = pd.DataFrame({"v": np.asarray(values, dtype=np.float64), "r": np.asarray(repos)})
    g = df.groupby("r", sort=True)["v"].agg(["sum", "count"])
    sums = g["sum"].to_numpy(dtype=np.float64)
    cnts = g["count"].to_numpy(dtype=np.float64)
    k = len(sums)
    ids = np.random.default_rng(seed).integers(k, size=(reps, k))
    boot = sums[ids].sum(axis=1) / cnts[ids].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(sums.sum() / cnts.sum()), float(lo), float(hi), k


def classify_pair(ab: float, ba: float, complete: int) -> tuple[str, str]:
    """Return (decision_category, detailed_category) for a pair.

    Raw prompt orientation (prompts.txt):
      - AB presents File A = fix-side (buggy), File B = clean partner.
      - BA presents File A = clean partner, File B = fix-side (buggy).
      - score_a_more_buggy > 50 selects File A (first); < 50 selects File B (second); == 50 ties.
    """
    if complete != 1:
        return "incomplete_excluded", "incomplete_excluded"
    s_ab = int(np.sign(ab - 50.0))
    s_ba = int(np.sign(ba - 50.0))
    if s_ab == 1 and s_ba == -1:
        return "same_direction", "same_both_buggy"
    if s_ab == -1 and s_ba == 1:
        return "same_direction", "same_both_clean"
    if s_ab == 1 and s_ba == 1:
        return "strict_opposite", "opposite_both_first"
    if s_ab == -1 and s_ba == -1:
        return "strict_opposite", "opposite_both_second"
    if s_ab == 0 and s_ba == -1:
        return "tie_involved", "tie_ab50_ba_buggy"
    if s_ab == 0 and s_ba == 1:
        return "tie_involved", "tie_ab50_ba_clean"
    if s_ab == 1 and s_ba == 0:
        return "tie_involved", "tie_ab_buggy_ba50"
    if s_ab == -1 and s_ba == 0:
        return "tie_involved", "tie_ab_clean_ba50"
    return "tie_involved", "tie_both50"


def verify_prompts_contract(prompts_path: Path) -> None:
    txt = prompts_path.read_text(encoding="utf-8-sig")
    assert "score_a_more_buggy" in txt
    assert "50 = completely tied / indistinguishable" in txt
    assert "55..99 = File A is more likely defective than File B" in txt
    assert "1..45 = File B is more likely defective than File A" in txt
    assert txt.count("===== FILE A =====") == 2
    assert txt.count("===== FILE B =====") == 2


def verify_flash_gap(
    h1: pd.DataFrame,
    h2: pd.DataFrame,
    h2_all: pd.DataFrame,
    legacy_parse_ok: pd.Series,
) -> dict[str, object]:
    """Verify why Flash lacks sufficient per-direction evidence for signed bias audit."""
    for forbidden in ("ab_score", "ba_score", "ab_ok", "ba_ok", "position_bias", "flip_agreement", "prefer_a"):
        assert forbidden not in h1.columns, f"Unexpected Flash H1 column {forbidden}"
    for forbidden in ("ab_score", "ba_score", "ab_ok", "ba_ok", "flip_agreement", "prefer_a"):
        assert forbidden not in h2_all.columns, f"Unexpected Flash H2 column {forbidden}"
    assert "position_bias" in h2_all.columns
    assert h2_all["bidir_score"].equals(h2["bidir_score"])

    h1_ok = legacy_parse_ok.loc[h1.index].astype(bool)
    h2_ok = legacy_parse_ok.loc[h2.index].astype(bool)
    assert int(h1_ok.sum()) == 79 and int((~h1_ok).sum()) == 1
    assert int(h2_ok.sum()) == 148 and int((~h2_ok).sum()) == 12

    # Check 2x scale and mathematical sign non-identifiability on H2 complete pairs:
    # Both pb = +(ab + ba - 100) and pb = -(ab + ba - 100) reconstruct valid integers in [1, 99].
    c = h2_all.loc[h2_ok]
    ab_pos = c["bidir_score"] + c["position_bias"] / 2.0
    ba_pos = 100.0 - c["bidir_score"] + c["position_bias"] / 2.0
    ab_neg = c["bidir_score"] - c["position_bias"] / 2.0
    ba_neg = 100.0 - c["bidir_score"] - c["position_bias"] / 2.0
    pos_valid = bool(
        np.all(ab_pos == np.rint(ab_pos))
        and np.all(ba_pos == np.rint(ba_pos))
        and (ab_pos.min() >= 0) and (ab_pos.max() <= 100)
        and (ba_pos.min() >= 0) and (ba_pos.max() <= 100)
    )
    neg_valid = bool(
        np.all(ab_neg == np.rint(ab_neg))
        and np.all(ba_neg == np.rint(ba_neg))
        and (ab_neg.min() >= 0) and (ab_neg.max() <= 100)
        and (ba_neg.min() >= 0) and (ba_neg.max() <= 100)
    )
    assert pos_valid and neg_valid, "Expected sign ambiguity in Flash H2 position_bias"
    assert float(h2_all["position_bias"].abs().max()) > 50.0, "Expected 2x scale in Flash H2 position_bias"
    return {
        "h1_complete": int(h1_ok.sum()),
        "h2_complete": int(h2_ok.sum()),
        "pooled_complete": int(h1_ok.sum() + h2_ok.sum()),
        "h2_pb_min": float(h2_all["position_bias"].min()),
        "h2_pb_max": float(h2_all["position_bias"].max()),
        "sign_ambiguous": pos_valid and neg_valid,
    }


def summarize_slice(
    judge_key: str,
    judge_label: str,
    scope: str,
    sub: pd.DataFrame,
    n_total_pairs: int,
) -> dict[str, object]:
    """Compute descriptive order-stability and position-bias statistics strictly on complete pairs."""
    comp = sub.loc[sub["complete"] == 1]
    n_comp = int(len(comp))
    n_inc = int(n_total_pairs - n_comp)
    assert n_comp > 0

    ab = comp["ab_score"].to_numpy(dtype=np.float64)
    ba = comp["ba_score"].to_numpy(dtype=np.float64)
    ba_buggy = 100.0 - ba  # restored to fix-side (buggy) orientation

    ab_win = wins(ab, 50.0)
    ba_win = wins(ba_buggy, 50.0)
    comb_win = comp["win"].to_numpy(dtype=np.float64)
    repos = comp["repo"].to_numpy()

    same_buggy = int(((ab > 50) & (ba < 50)).sum())
    same_clean = int(((ab < 50) & (ba > 50)).sum())
    same_strict = same_buggy + same_clean

    opp_first = int(((ab > 50) & (ba > 50)).sum())
    opp_second = int(((ab < 50) & (ba < 50)).sum())
    opp_strict = opp_first + opp_second

    tie_ab50_ba_buggy = int(((ab == 50) & (ba < 50)).sum())
    tie_ab50_ba_clean = int(((ab == 50) & (ba > 50)).sum())
    tie_ab_buggy_ba50 = int(((ab > 50) & (ba == 50)).sum())
    tie_ab_clean_ba50 = int(((ab < 50) & (ba == 50)).sum())
    tie_both50 = int(((ab == 50) & (ba == 50)).sum())
    tie_any = (
        tie_ab50_ba_buggy
        + tie_ab50_ba_clean
        + tie_ab_buggy_ba50
        + tie_ab_clean_ba50
        + tie_both50
    )
    assert same_strict + opp_strict + tie_any == n_comp
    assert int(comp["flip_agreement"].sum()) == same_strict

    # Raw prompt orientation (File A = first file presented, File B = second file presented)
    ab_first = int((ab > 50).sum())
    ab_second = int((ab < 50).sum())
    ab_tie = int((ab == 50).sum())
    ba_first = int((ba > 50).sum())
    ba_second = int((ba < 50).sum())
    ba_tie = int((ba == 50).sum())

    n_calls = 2 * n_comp
    calls_first = ab_first + ba_first
    calls_second = ab_second + ba_second
    calls_tie = ab_tie + ba_tie
    assert calls_first + calls_second + calls_tie == n_calls

    prefer_a_mean = float(comp["prefer_a"].mean())
    assert abs(prefer_a_mean - (calls_first + 0.5 * calls_tie) / n_calls) < 1e-12

    ab_acc = float(ab_win.mean())
    ba_acc = float(ba_win.mean())
    comb_acc = float(comb_win.mean())
    ab_minus_ba = float((ab_win - ba_win).mean())
    # Exact algebraic identity because AB places buggy first and BA places buggy second:
    assert abs(ab_minus_ba - 2.0 * (prefer_a_mean - 0.5)) < 1e-12
    assert abs(ab_minus_ba - (calls_first - calls_second) / n_calls) < 1e-12

    pb = comp["position_bias"].to_numpy(dtype=np.float64)
    d_mean, d_lo, d_hi, n_repos = cluster_ratio_boot_ci(ab_win - ba_win, repos)
    pb_mean, pb_lo, pb_hi, _ = cluster_ratio_boot_ci(pb, repos)
    assert abs(d_mean - ab_minus_ba) < 1e-12
    assert abs(pb_mean - float(pb.mean())) < 1e-12

    return {
        "judge": judge_key,
        "label": judge_label,
        "scope": scope,
        "status": "evaluated",
        "n_total_pairs": n_total_pairs,
        "n_complete_pairs": n_comp,
        "n_incomplete_pairs": n_inc,
        "n_repos": n_repos,
        "n_paired_calls": n_calls,
        "ab_acc": ab_acc,
        "ab_wins": float(ab_win.sum()),
        "ba_acc_restored": ba_acc,
        "ba_wins_restored": float(ba_win.sum()),
        "comb_acc_complete": comb_acc,
        "comb_wins_complete": float(comb_win.sum()),
        "ab_minus_ba_acc": ab_minus_ba,
        "ab_minus_ba_ci_lo": d_lo,
        "ab_minus_ba_ci_hi": d_hi,
        "same_dir_strict_n": same_strict,
        "same_dir_strict_rate": same_strict / n_comp,
        "same_both_buggy_n": same_buggy,
        "same_both_clean_n": same_clean,
        "strict_opposite_n": opp_strict,
        "strict_opposite_rate": opp_strict / n_comp,
        "opposite_both_first_n": opp_first,
        "opposite_both_second_n": opp_second,
        "tie_involved_n": tie_any,
        "tie_involved_rate": tie_any / n_comp,
        "tie_ab50_ba_buggy_n": tie_ab50_ba_buggy,
        "tie_ab50_ba_clean_n": tie_ab50_ba_clean,
        "tie_ab_buggy_ba50_n": tie_ab_buggy_ba50,
        "tie_ab_clean_ba50_n": tie_ab_clean_ba50,
        "tie_both50_n": tie_both50,
        "archived_flip_agree_n": int(comp["flip_agreement"].sum()),
        "archived_flip_disagree_n": int((comp["flip_agreement"] == 0).sum()),
        "ab_first_n": ab_first,
        "ab_second_n": ab_second,
        "ab_tie_n": ab_tie,
        "ba_first_n": ba_first,
        "ba_second_n": ba_second,
        "ba_tie_n": ba_tie,
        "calls_first_n": calls_first,
        "calls_first_rate": calls_first / n_calls,
        "calls_second_n": calls_second,
        "calls_second_rate": calls_second / n_calls,
        "calls_tie_n": calls_tie,
        "calls_tie_rate": calls_tie / n_calls,
        "prefer_a_mean": prefer_a_mean,
        "pos_bias_mean": pb_mean,
        "pos_bias_ci_lo": pb_lo,
        "pos_bias_ci_hi": pb_hi,
        "pos_bias_median": float(np.median(pb)),
        "pos_bias_abs_mean": float(np.abs(pb).mean()),
        "pos_bias_pos_n": int((pb > 0).sum()),
        "pos_bias_zero_n": int((pb == 0).sum()),
        "pos_bias_neg_n": int((pb < 0).sum()),
        "ab_score_mean": float(ab.mean()),
        "ba_score_mean": float(ba.mean()),
        "ba_buggy_score_mean": float(ba_buggy.mean()),
        "notes": "complete bidirectional pairs only; no imputed scores used",
    }


def format_tex_table(sum_df: pd.DataFrame, out_path: Path) -> None:
    rows_map = {(r.judge, r.scope): r for r in sum_df.itertuples(index=False)}
    spec = [
        ("astra", "H1", "Astra (Holdout-1)", False),
        ("astra", "H2", "Astra (Holdout-2)", False),
        ("astra", "Pooled", "Astra (Pooled)", True),
        ("opus", "H1", "Opus (Holdout-1)", False),
        ("opus", "H2", "Opus (Holdout-2)", False),
        ("opus", "Pooled", "Opus (Pooled)", False),
        ("opus", "Pooled_common229", "Opus (Astra-complete 229)", False),
    ]

    lines = [
        r"\begin{table*}[t]\centering",
        r"\caption{Post-hoc order-stability and position-bias audit on complete bidirectional judge pairs (no imputed directions).}",
        r"\label{t:order31}\footnotesize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule",
        r"Judge / Cohort & Complete & $AB$ acc. & $BA$ acc. & $AB{-}BA$ (pp) & Same-dir & Strict opp. & Tie-inv. & Calls (1st/2nd/tie) & 1st share & Mean bias\\\midrule",
    ]

    for judge_key, scope, label, add_mid in spec:
        r = rows_map[(judge_key, scope)]
        comp_str = f"{int(r.n_complete_pairs)}/{int(r.n_total_pairs)}"
        same_str = f"{int(r.same_dir_strict_n)} ({100 * r.same_dir_strict_rate:.1f}\\%)"
        opp_str = f"{int(r.strict_opposite_n)} ({100 * r.strict_opposite_rate:.1f}\\%)"
        tie_str = f"{int(r.tie_involved_n)} ({100 * r.tie_involved_rate:.1f}\\%)"
        calls_str = f"{int(r.calls_first_n)}/{int(r.calls_second_n)}/{int(r.calls_tie_n)}"
        diff_str = f"${100 * r.ab_minus_ba_acc:+.2f}$"
        pb_str = f"${r.pos_bias_mean:+.2f}$"
        lines.append(
            f"{label} & {comp_str} & {r.ab_acc:.4f} & {r.ba_acc_restored:.4f} & "
            f"{diff_str} & {same_str} & {opp_str} & {tie_str} & "
            f"{calls_str} & {r.prefer_a_mean:.4f} & {pb_str}\\\\"
        )
        if add_mid:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Post-hoc audit restricted to pairs with both $AB$ and $BA$ responses valid (excluding Astra's 11 incomplete pairs; Flash is omitted because Holdout-1 lacks per-direction scores and Holdout-2 omits raw direction fields). "
        r"$AB$ places the fix-side file first (File~A) and $BA$ places the partner first, with $BA$ scores restored via $100{-}BA$ and exact-50 ties worth 0.5. "
        r"Same-dir counts strict non-tie agreement on the same file (Opus's five one-direction exact-50 ties are counted separately alongside 46 strict opposites). "
        r"Calls count $2N$ paired prompt presentations (not independent trials); 1st share $=(\text{1st}+0.5\cdot\text{tie})/(2N)$ satisfies $AB{-}BA = 2(\text{1st share}-0.5)$, and Mean bias is $(AB+BA-100)/2$ (positive favors File~A).\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    verify_prompts_contract(ev.parent / "prompts.txt")

    # 1. Load canonical 240-pair index (80 H1 + 160 H2) strictly aligned by pair_id
    h1 = read_indexed(ev / "src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv")
    h2 = read_indexed(ev / "src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv")
    w = pd.concat([h1, h2])
    w["cohort"] = ["H1"] * len(h1) + ["H2"] * len(h2)
    assert len(w) == 240 and w.index.is_unique and w["repo"].nunique() == 24

    astra = read_indexed(ev / "inputs/phase3/pair_scores_pooled24_astra.csv").loc[w.index].copy()
    opus = read_indexed(ev / "inputs/phase3/pair_scores_pooled24_claude.csv").loc[w.index].copy()
    h2_all = read_indexed(
        ev / "inputs/r/03_p5_remediation/step2_holdout2/eval/holdout2_all_pair_scores.csv"
    ).loc[h2.index]

    for df in (astra, opus):
        for col in ("repo", "sloc_buggy", "sloc_clean", "buggy_is_shorter", "cb", "cc", "hist", "judge", "fusion"):
            assert w[col].equals(df[col]), f"Shared column mismatch on {col}"
        df["cohort"] = w["cohort"]
    assert astra["legacy_parse_ok"].equals(opus["legacy_parse_ok"])

    # 2. Verify orientation, transposition, failure flags, and archived derived columns
    for key, df, exp_comp in [("astra", astra, 229), ("opus", opus, 240)]:
        comp_calc = (df["ab_ok"] == 1) & (df["ba_ok"] == 1)
        assert comp_calc.equals(df["complete"] == 1), f"complete mismatch in {key}"
        assert int(comp_calc.sum()) == exp_comp, f"complete count mismatch in {key}"

        # Confirm archived missing-direction scores are imputed to 50.0 and derived columns are NaN
        inc = df.loc[df["complete"] == 0]
        if len(inc):
            assert (inc.loc[inc["ab_ok"] == 0, "ab_score"] == 50.0).all()
            assert (inc.loc[inc["ba_ok"] == 0, "ba_score"] == 50.0).all()
            assert inc[["flip_agreement", "position_bias", "prefer_a"]].isna().all().all()

        # Verify archived pair_score, win, position_bias, prefer_a, flip_agreement
        u = df["ab_score"].where(df["ab_ok"] == 1, 50.0)
        v = df["ba_score"].where(df["ba_ok"] == 1, 50.0)
        s = (100.0 + u - v) / 2.0
        s.iloc[:80] = s.iloc[:80].where(df["complete"].iloc[:80] == 1, 50.0)
        assert np.array_equal(s.to_numpy(), df["pair_score"].to_numpy()), key
        assert np.array_equal(wins(s, 50.0), df["win"].to_numpy()), key

        c = df.loc[df["complete"] == 1]
        assert np.all(c["ab_score"] == np.rint(c["ab_score"]))
        assert np.all(c["ba_score"] == np.rint(c["ba_score"]))
        pb_expected = (c["ab_score"] + c["ba_score"] - 100.0) / 2.0
        assert np.allclose(c["position_bias"], pb_expected, atol=0.0), key
        pa_expected = (wins(c["ab_score"], 50.0) + wins(c["ba_score"], 50.0)) / 2.0
        assert np.allclose(c["prefer_a"], pa_expected, atol=0.0), key
        fa_expected = (
            ((c["ab_score"] > 50.0) & (c["ba_score"] < 50.0))
            | ((c["ab_score"] < 50.0) & (c["ba_score"] > 50.0))
        ).astype(float)
        assert np.array_equal(c["flip_agreement"].to_numpy(), fa_expected.to_numpy()), key

    # 3. Verify Flash evidence gap programmatically
    flash_gap = verify_flash_gap(h1, h2, h2_all, astra["legacy_parse_ok"])

    # 4. Build per-pair audit ledger (480 rows: 240 Astra + 240 Opus)
    pair_rows: list[dict[str, object]] = []
    for key, df in [("astra", astra), ("opus", opus)]:
        for pair_id, r in df.iterrows():
            comp = int(r["complete"] == 1)
            ab_ok = int(r["ab_ok"] == 1)
            ba_ok = int(r["ba_ok"] == 1)
            ab_raw = float(r["ab_score"]) if ab_ok else np.nan
            ba_raw = float(r["ba_score"]) if ba_ok else np.nan
            ba_buggy = (100.0 - ba_raw) if ba_ok else np.nan
            ab_win = float(wins(ab_raw, 50.0)) if comp else np.nan
            ba_win = float(wins(ba_buggy, 50.0)) if comp else np.nan
            cat, detail = classify_pair(ab_raw, ba_raw, comp)
            ab_choice = ("first" if ab_raw > 50 else ("second" if ab_raw < 50 else "tie")) if comp else "excluded"
            ba_choice = ("first" if ba_raw > 50 else ("second" if ba_raw < 50 else "tie")) if comp else "excluded"
            pair_rows.append(
                {
                    "judge": key,
                    "pair_id": pair_id,
                    "cohort": r["cohort"],
                    "repo": r["repo"],
                    "language": r["language"],
                    "buggy_is_shorter": bool(r["buggy_is_shorter"]),
                    "ab_ok": ab_ok,
                    "ba_ok": ba_ok,
                    "complete": comp,
                    "ab_score_raw_valid": ab_raw,
                    "ba_score_raw_valid": ba_raw,
                    "ba_buggy_restored_valid": ba_buggy,
                    "ab_win_complete": ab_win,
                    "ba_win_restored_complete": ba_win,
                    "ab_minus_ba_win_complete": (ab_win - ba_win) if comp else np.nan,
                    "archived_pair_score": float(r["pair_score"]),
                    "archived_win": float(r["win"]),
                    "ab_prompt_choice": ab_choice,
                    "ba_prompt_choice": ba_choice,
                    "decision_category": cat,
                    "detailed_category": detail,
                    "archived_flip_agreement": float(r["flip_agreement"]) if comp else np.nan,
                    "archived_prefer_a": float(r["prefer_a"]) if comp else np.nan,
                    "archived_position_bias": float(r["position_bias"]) if comp else np.nan,
                }
            )
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(ev / "order31_pairs.csv", index=False)

    # 5. Build summary ledger (Astra H1/H2/Pooled, Opus H1/H2/Pooled/Common229, plus Flash gap rows)
    sum_rows: list[dict[str, object]] = []
    for key, label, df in [("astra", "Astra", astra), ("opus", "Opus", opus)]:
        sum_rows.append(summarize_slice(key, label, "H1", df.loc[df["cohort"] == "H1"], 80))
        sum_rows.append(summarize_slice(key, label, "H2", df.loc[df["cohort"] == "H2"], 160))
        sum_rows.append(summarize_slice(key, label, "Pooled", df, 240))

    common229 = opus.loc[astra["complete"] == 1].copy()
    sum_rows.append(summarize_slice("opus", "Opus (Astra-complete 229)", "Pooled_common229", common229, 229))

    # Document Flash evidence gap explicitly in summary CSV (without fabricating directional stats)
    sum_rows.append(
        {
            "judge": "flash",
            "label": "Flash (excluded: insufficient directional archive)",
            "scope": "Pooled",
            "status": "excluded_insufficient_evidence",
            "n_total_pairs": 240,
            "n_complete_pairs": flash_gap["pooled_complete"],
            "n_incomplete_pairs": 240 - int(flash_gap["pooled_complete"]),
            "n_repos": 24,
            "notes": (
                "H1 (79/80 legacy_parse_ok) has no archived ab_score/ba_score/position_bias; "
                "H2 (148/160 legacy_parse_ok) holdout2_all_pair_scores.csv lacks ab_score/ba_score/ab_ok/ba_ok "
                "and stores only a 2x-scaled position_bias (min=-87, max=+80) whose sign "
                "(+(ab+ba-100) vs -(ab+ba-100)) is mathematically unidentifiable from bundled files alone."
            ),
        }
    )

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(ev / "order31_summary.csv", index=False)

    # 6. Emit concise LaTeX table
    format_tex_table(sum_df, ev.parent / "generated/order31.tex")

    print("Verified prompts.txt contract, AB/BA orientation, archived derived definitions, and Flash evidence gap.")
    eval_df = sum_df.loc[sum_df["status"] == "evaluated"]
    cols = [
        "judge",
        "scope",
        "n_complete_pairs",
        "ab_acc",
        "ba_acc_restored",
        "ab_minus_ba_acc",
        "same_dir_strict_n",
        "strict_opposite_n",
        "tie_involved_n",
        "calls_first_n",
        "calls_second_n",
        "calls_tie_n",
        "prefer_a_mean",
        "pos_bias_mean",
    ]
    print(eval_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
