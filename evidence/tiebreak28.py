"""Post-hoc tie-breaking sensitivity analysis on the 39 history ties (v28/v29).

Standalone, deterministic, read-only over packaged pairwise scores.
Run from source/evidence/:
    python -X utf8 -B tiebreak28.py

Inputs (read-only):
  - src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv
  - src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv
  - inputs/phase3/pair_scores_pooled24_astra.csv
  - inputs/phase3/pair_scores_pooled24_claude.csv
  - routing_sensitivity.csv (cross-check of direct judge tie-breaking)

Outputs:
  - tiebreak28_summary.csv
  - tiebreak28_comparisons.csv
  - ../generated/tiebreak28.tex
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as st


def read_indexed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, float_precision="round_trip").set_index("pair_id")
    assert df.index.is_unique, f"Duplicate pair_id in {path}"
    return df


def wins(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series | float) -> np.ndarray:
    return 0.5 + 0.5 * np.sign(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))


def boot_ci(values: np.ndarray, seed: int = 42, reps: int = 50000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def exact_flip_p(int_diffs: np.ndarray) -> float:
    c = Counter({0: 1})
    for h in int_diffs:
        h_int = int(h)
        nxt: Counter[int] = Counter()
        for k, cnt in c.items():
            nxt[k + h_int] += cnt
            nxt[k - h_int] += cnt
        c = nxt
    obs = abs(int(np.sum(int_diffs)))
    return float(sum(cnt for k, cnt in c.items() if abs(k) >= obs) / (2 ** len(int_diffs)))


def wilcoxon_p(int_diffs: np.ndarray) -> float:
    if not np.any(int_diffs != 0):
        return 1.0
    return float(st.wilcoxon(int_diffs, zero_method="wilcox", method="approx").pvalue)


def paired_repo_stats(
    a: pd.Series, b: pd.Series, repos: pd.Series
) -> dict[str, float | int]:
    diff_int = ((a - b) * 2.0).groupby(repos, sort=True).sum()
    assert np.allclose(diff_int, np.rint(diff_int), atol=1e-12)
    d_int = np.rint(diff_int).astype(int).to_numpy()
    d_mean = d_int / 20.0
    assert len(d_mean) == 24
    lo, hi = boot_ci(d_mean, seed=42, reps=50000)
    return {
        "delta": float(d_mean.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "p_wilcox": wilcoxon_p(d_int),
        "p_flip": exact_flip_p(d_int),
        "repo_pos": int((d_int > 0).sum()),
        "repo_tie": int((d_int == 0).sum()),
        "repo_neg": int((d_int < 0).sum()),
    }


def format_tex_table(
    sum_df: pd.DataFrame, comp_df: pd.DataFrame, out_path: Path
) -> None:
    comp_map = {
        (r.judge_rule, r.control_rule): r for r in comp_df.itertuples(index=False)
    }

    def fmt_cmp(rule: str, ctrl: str) -> str:
        if rule == ctrl:
            return "--"
        r = comp_map[(rule, ctrl)]
        return f"{100 * r.delta_p24:+.2f} [{100 * r.ci_lo:+.2f}, {100 * r.ci_hi:+.2f}]"

    lines = [
        r"\begin{table*}[tp]\centering",
        r"\caption{Post-hoc offline replay on the same 39 historical tie-breaking opportunities: SLOC controls and uniform 0.5 missing-direction fallback.}",
        r"\label{t:tiebreak28}\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lrrrrccc@{}}\toprule",
        r"Tie-break rule (39 ties) & H1 & H2 & Pooled & Tie wins & Inc./chg. & vs.\ Longer (pp) [95\% CI] & vs.\ Shorter (pp) [95\% CI]\\\midrule",
    ]

    order = [
        ("history", False),
        ("longer_first", False),
        ("shorter_first", True),
        ("flash", False),
        ("flash_fb05", False),
        ("astra", False),
        ("astra_fb05", False),
        ("opus", False),
        ("opus_fb05", False),
    ]
    sum_map = {r.rule: r for r in sum_df.itertuples(index=False)}
    for key, add_mid in order:
        r = sum_map[key]
        if key == "history":
            inc_str = "--"
        elif key in ("longer_first", "shorter_first"):
            inc_str = "0 / 0"
        elif key.endswith("_fb05"):
            inc_str = f"{int(r.incomplete_ties)} / {int(r.changed_ties)}"
        else:
            inc_str = f"{int(r.incomplete_ties)} / --"
        lines.append(
            f"{r.label} & {r.h1_acc:.4f} & {r.h2_acc:.4f} & {r.p24_acc:.4f} & "
            f"{r.p24_tie_wins:.1f}/39 & {inc_str} & "
            f"{fmt_cmp(key, 'longer_first')} & {fmt_cmp(key, 'shorter_first')}\\\\"
        )
        if add_mid:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Offline replay over the same 240 external pairs (24 repositories; 201 non-tie decisions unchanged). "
        r"Only the 39 history ties are resolved, with actual runtime, API, and deployment costs unknown. "
        r"Both SLOC directions are reported without post-hoc selection (0 equal-SLOC ties). "
        r"Judge rows use direct pair scores rather than batch fusion; Inc./chg.\ counts incomplete ties and ties altered by uniform 0.5 fallback. "
        r"The last two columns give 240-pair paired differences with unadjusted 24-repository cluster 95\% intervals on unblinded scores, not superiority or cost claims.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent

    # 1. Load and align all packaged pairwise CSVs strictly by pair_id
    h1 = read_indexed(ev / "src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv")
    h2 = read_indexed(ev / "src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv")
    w = pd.concat([h1, h2])
    assert len(w) == 240 and w.index.is_unique and w["repo"].nunique() == 24
    assert (w.groupby("repo").size() == 10).all()
    assert (w.groupby("repo")["buggy_is_shorter"].sum() == 5).all()

    astra = read_indexed(ev / "inputs/phase3/pair_scores_pooled24_astra.csv").loc[w.index]
    opus = read_indexed(ev / "inputs/phase3/pair_scores_pooled24_claude.csv").loc[w.index]

    # 2. Verify column semantics and prohibit substituting fusion scores for direct judgments
    for col in ("repo", "sloc_buggy", "sloc_clean", "buggy_is_shorter", "cb", "cc", "hist", "judge", "fusion"):
        assert w[col].equals(astra[col]), f"Astra mismatch on shared column {col}"
        assert w[col].equals(opus[col]), f"Opus mismatch on shared column {col}"
    assert astra["legacy_parse_ok"].equals(opus["legacy_parse_ok"])

    # History definition check
    assert np.array_equal(wins(w["cb"], w["cc"]), w["hist"].to_numpy())
    tie = w["cb"] == w["cc"]
    assert tie.equals(w["hist"] == 0.5)
    assert int(tie.sum()) == 39
    assert int(tie.iloc[:80].sum()) == 8 and int(tie.iloc[80:].sum()) == 31

    # Direct Flash check (follows pair_checks.py / audit.py; distinct from batch fusion)
    assert np.array_equal(wins(w["bidir_score"], 50.0), w["judge"].to_numpy())
    assert int((w["judge"] != w["fusion"]).sum()) > 0, "Flash judge must differ from batch fusion"

    # Direct Astra & Opus checks (win column is model direct score; judge column is copied Flash; fusion_win is batch fusion)
    for label, df, expected_complete in [("astra", astra, 229), ("opus", opus, 240)]:
        u = df["ab_score"].where(df["ab_ok"] == 1, 50.0)
        v = df["ba_score"].where(df["ba_ok"] == 1, 50.0)
        s = (100.0 + u - v) / 2.0
        s.iloc[:80] = s.iloc[:80].where(df["complete"].iloc[:80] == 1, 50.0)
        assert np.array_equal(s.to_numpy(), df["pair_score"].to_numpy()), label
        assert np.array_equal(wins(s, 50.0), df["win"].to_numpy()), label
        assert int((df["complete"] == 1).sum()) == expected_complete, label
        assert int((df["win"] != df["fusion_win"]).sum()) > 0, f"{label} win must differ from fusion_win"
        assert int((df["win"] != df["judge"]).sum()) > 0, f"{label} win must differ from copied Flash judge"

    flash_complete = astra["legacy_parse_ok"].astype(bool)
    assert int(flash_complete.sum()) == 227 and int((~flash_complete).sum()) == 13
    assert int((~flash_complete.iloc[:80]).sum()) == 1 and int((~flash_complete.iloc[80:]).sum()) == 12

    # 3. Construct tie-breaking rules (ONLY on the 39 ties; other 201 pairs preserve history)
    H = w["hist"]
    equal_sloc_ties = int((w.loc[tie, "sloc_buggy"] == w.loc[tie, "sloc_clean"]).sum())
    assert equal_sloc_ties == 0
    longer_sig = pd.Series(wins(w["sloc_buggy"], w["sloc_clean"]), index=w.index)
    shorter_sig = pd.Series(wins(w["sloc_clean"], w["sloc_buggy"]), index=w.index)
    assert int(longer_sig[tie].sum()) == 20 and int(shorter_sig[tie].sum()) == 19
    assert int(longer_sig.iloc[:80][tie.iloc[:80]].sum()) == 5
    assert int(longer_sig.iloc[80:][tie.iloc[80:]].sum()) == 15

    rules: dict[str, pd.Series] = {
        "history": H.copy(),
        "longer_first": H.where(~tie, longer_sig),
        "shorter_first": H.where(~tie, shorter_sig),
        "flash": H.where(~tie, w["judge"]),
        "astra": H.where(~tie, astra["win"]),
        "opus": H.where(~tie, opus["win"]),
        "flash_fb05": H.where(~tie, w["judge"].where(flash_complete, 0.5)),
        "astra_fb05": H.where(~tie, astra["win"].where(astra["complete"] == 1, 0.5)),
        "opus_fb05": H.where(~tie, opus["win"].where(opus["complete"] == 1, 0.5)),
    }

    # Verify all 201 non-tie pairs remain strictly identical to history for every rule
    for k, s in rules.items():
        assert s[~tie].equals(H[~tie]), f"Non-tie pair altered in {k}"

    # Cross-check direct Flash/Astra/Opus tie-breaking against routing_sensitivity.csv (<1e-12)
    rt = pd.read_csv(ev / "routing_sensitivity.csv", float_precision="round_trip")
    for k, rt_key in [("flash", "judge"), ("astra", "astra"), ("opus", "claude")]:
        ref = rt[(rt["route"] == rt_key) & (rt["vs"] == "history")].iloc[0]
        st_h = paired_repo_stats(rules[k], H, w["repo"])
        assert abs(float(rules[k].mean()) - float(ref["p24"])) < 1e-12
        assert abs(float(rules[k].iloc[:80].mean()) - float(ref["H1"])) < 1e-12
        assert abs(float(rules[k].iloc[80:].mean()) - float(ref["H2"])) < 1e-12
        assert abs(st_h["ci_lo"] - float(ref["lo"])) < 1e-12
        assert abs(st_h["ci_hi"] - float(ref["hi"])) < 1e-12
        assert abs(st_h["p_flip"] - float(ref["p_flip"])) < 1e-12

    # Track incomplete and changed ties
    inc_masks = {
        "history": pd.Series(False, index=w.index),
        "longer_first": pd.Series(False, index=w.index),
        "shorter_first": pd.Series(False, index=w.index),
        "flash": tie & (~flash_complete),
        "flash_fb05": tie & (~flash_complete),
        "astra": tie & (astra["complete"] == 0),
        "astra_fb05": tie & (astra["complete"] == 0),
        "opus": tie & (opus["complete"] == 0),
        "opus_fb05": tie & (opus["complete"] == 0),
    }
    base_for_fb = {
        "flash_fb05": "flash",
        "astra_fb05": "astra",
        "opus_fb05": "opus",
    }
    meta = [
        ("history", "History (ties = 0.5)", "baseline"),
        ("longer_first", "Longer-file-first", "cheap_size"),
        ("shorter_first", "Shorter-file-first", "cheap_size"),
        ("flash", "Flash (direct)", "judge_direct"),
        ("flash_fb05", "Flash (0.5 fallback)", "judge_fb05"),
        ("astra", "Astra (direct)", "judge_direct"),
        ("astra_fb05", "Astra (0.5 fallback)", "judge_fb05"),
        ("opus", "Opus (direct)", "judge_direct"),
        ("opus_fb05", "Opus (0.5 fallback)", "judge_fb05"),
    ]

    # Verify exact incomplete/changed tie counts
    assert int(inc_masks["flash"].sum()) == 3
    assert int((rules["flash"] != rules["flash_fb05"]).sum()) == 2
    assert int(inc_masks["astra"].sum()) == 3
    assert int((rules["astra"] != rules["astra_fb05"]).sum()) == 2
    assert int(inc_masks["opus"].sum()) == 0
    assert int((rules["opus"] != rules["opus_fb05"]).sum()) == 0

    # 4. Build summary ledger
    sum_rows = []
    for key, label, cat in meta:
        s = rules[key]
        st_h = paired_repo_stats(s, H, w["repo"])
        chg = int((s != rules[base_for_fb[key]]).sum()) if key in base_for_fb else 0
        sum_rows.append(
            {
                "rule": key,
                "label": label,
                "category": cat,
                "h1_acc": float(s.iloc[:80].mean()),
                "h1_tie_wins": float(s.iloc[:80][tie.iloc[:80]].sum()),
                "h1_ties": 8,
                "h2_acc": float(s.iloc[80:].mean()),
                "h2_tie_wins": float(s.iloc[80:][tie.iloc[80:]].sum()),
                "h2_ties": 31,
                "p24_acc": float(s.mean()),
                "p24_wins": float(s.sum()),
                "p24_tie_wins": float(s[tie].sum()),
                "p24_ties": 39,
                "equal_sloc_ties": equal_sloc_ties,
                "incomplete_ties": int(inc_masks[key].sum()),
                "changed_ties": chg,
                "delta_vs_hist": st_h["delta"],
                "ci_lo_vs_hist": st_h["ci_lo"],
                "ci_hi_vs_hist": st_h["ci_hi"],
                "p_wilcox_vs_hist": st_h["p_wilcox"],
                "p_flip_vs_hist": st_h["p_flip"],
                "repo_pos": st_h["repo_pos"],
                "repo_tie": st_h["repo_tie"],
                "repo_neg": st_h["repo_neg"],
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(ev / "tiebreak28_summary.csv", index=False)

    # 5. Build paired same-denominator comparisons ledger
    comp_rows = []
    for key, _, _ in meta:
        for ctrl in ("longer_first", "shorter_first"):
            if key == ctrl:
                continue
            st_c = paired_repo_stats(rules[key], rules[ctrl], w["repo"])
            chg = int((rules[key] != rules[base_for_fb[key]]).sum()) if key in base_for_fb else 0
            comp_rows.append(
                {
                    "judge_rule": key,
                    "control_rule": ctrl,
                    "fallback_mode": "uniform_0.5" if key.endswith("_fb05") else "original",
                    "incomplete_ties": int(inc_masks[key].sum()),
                    "changed_ties": chg,
                    "judge_p24": float(rules[key].mean()),
                    "control_p24": float(rules[ctrl].mean()),
                    "judge_tie_wins": float(rules[key][tie].sum()),
                    "control_tie_wins": float(rules[ctrl][tie].sum()),
                    "tie_win_diff": float(rules[key][tie].sum() - rules[ctrl][tie].sum()),
                    "delta_p24": st_c["delta"],
                    "ci_lo": st_c["ci_lo"],
                    "ci_hi": st_c["ci_hi"],
                    "p_wilcox": st_c["p_wilcox"],
                    "p_flip": st_c["p_flip"],
                    "repo_pos": st_c["repo_pos"],
                    "repo_tie": st_c["repo_tie"],
                    "repo_neg": st_c["repo_neg"],
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(ev / "tiebreak28_comparisons.csv", index=False)

    # 6. Emit concise LaTeX table
    format_tex_table(sum_df, comp_df, ev.parent / "generated/tiebreak28.tex")

    print("Verified column alignment, direct vs fusion separation, and routing_sensitivity.csv parity (<1e-12).")
    print(sum_df[["rule", "h1_acc", "h2_acc", "p24_acc", "p24_tie_wins", "incomplete_ties", "changed_ties"]].to_string(index=False))
    print()
    sub_c = comp_df[comp_df["judge_rule"].isin(["flash", "flash_fb05", "astra", "astra_fb05", "opus", "opus_fb05"])]
    print(sub_c[["judge_rule", "control_rule", "tie_win_diff", "delta_p24", "ci_lo", "ci_hi", "repo_pos", "repo_tie", "repo_neg"]].to_string(index=False))


if __name__ == "__main__":
    main()
