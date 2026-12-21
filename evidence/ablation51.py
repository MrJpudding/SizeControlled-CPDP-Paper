"""Strictly offline verification, statistics reconstruction, and table builder for v51 2x2 ablation.

Does NOT import torch, scikit-learn, or subprocess, and does NOT access external
caches or network resources. Reads only bundled anonymized pair-level scores
(ablation51_pairs.csv), training metadata (ablation51_meta.json), and bundled
archived Phase-2 pair CSVs (inputs/phase2/pair_scores_holdout*.csv).

Independently rebuilds:
  - ablation51_cells.csv      (120 rows: 3 scopes x 5 models x 2 heads x 4 conditions)
  - ablation51_contrasts.csv  (150 rows: 3 scopes x 5 models x 2 heads x 5 paired effects)
  - ablation51_replay.csv     (60 rows: 3 scopes x 5 models x 2 heads x 2 archived conditions)
  - ../generated/ablation51.tex (compact manuscript table for Section VI-C)

Run from source/evidence/:
    python -X utf8 -B ablation51.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
REPS = 50000

MODELS = [
    ("codet5p_110m_emb", "CodeT5+"),
    ("jina_code_v2", "Jina-Code-v2"),
    ("qwen25_coder_1_5b", "Qwen 1.5B"),
    ("qwen25_coder_3b", "Qwen 3B"),
    ("starcoder2_3b", "StarCoder2-3B"),
]
MODEL_KEYS = [m[0] for m in MODELS]
MODEL_LABELS = dict(MODELS)

HEADS = [("linear", "Linear"), ("mlp", "MLP")]
CONDS = [
    ("base", 0, 0),
    ("r_only", 1, 0),
    ("p_only", 0, 1),
    ("rp", 1, 1),
]
SCOPES = ["Pooled", "H2", "H1"]

CONTRASTS = [
    "R_minus_Base",
    "P_minus_Base",
    "RP_minus_R",
    "RP_minus_P",
    "Interaction_RP_R_P_Base",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_win(sb: np.ndarray, sc: np.ndarray) -> np.ndarray:
    diff = sb - sc
    return np.where(diff > 1e-12, 1.0, np.where(diff < -1e-12, 0.0, 0.5))


def pure_python_pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy)


def repo_means(frame: pd.DataFrame, values: np.ndarray, repos_sorted: list[str]) -> np.ndarray:
    s = pd.Series(values, index=frame.index)
    grp = s.groupby(frame["repo"]).mean()
    return grp.reindex(repos_sorted).to_numpy(dtype=np.float64)


def bootstrap_ci(repo_vals: np.ndarray, draw_idx: np.ndarray) -> tuple[float, float, float]:
    est = float(np.mean(repo_vals))
    boot = repo_vals[draw_idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return est, float(lo), float(hi)


def fmt_pp(val: float) -> str:
    if abs(val) < 1e-12:
        return "0.00"
    s = f"{100.0 * val:+.2f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def fmt_r(val: float) -> str:
    if abs(val) < 1e-12:
        return "0.000"
    s = f"{val:+.3f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def fmt_sci_ceil_tex(val: float, sig: int = 3) -> str:
    """Format a positive float as an upper bound in scientific notation (rounding UP)."""
    assert val > 0.0
    exp = math.floor(math.log10(val))
    scale = 10.0 ** (exp - (sig - 1))
    mant_int = math.ceil(val / scale - 1e-12)
    if mant_int >= 10 ** sig:
        mant_int //= 10
        exp += 1
    mant = mant_int / (10 ** (sig - 1))
    return rf"{mant:.{sig - 1}f}\times 10^{{{exp}}}"


def fmt_ci_pp(val: float, lo: float, hi: float) -> str:
    return f"{fmt_pp(val)} [{fmt_pp(lo)}, {fmt_pp(hi)}]"


def build_table_tex(
    cells_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    replay_df: pd.DataFrame,
    out_tex: Path,
) -> None:
    c_p = cells_df[cells_df["scope"] == "Pooled"].set_index(["model", "head", "condition"])
    c_h2 = cells_df[cells_df["scope"] == "H2"].set_index(["model", "head", "condition"])
    ct_p = contrasts_df[contrasts_df["scope"] == "Pooled"].set_index(["model", "head", "contrast"])

    tot_mism = int(replay_df[replay_df["scope"].isin(["H1", "H2"])]["n_win_mismatches"].sum())
    max_raw = float(replay_df["max_abs_score_diff"].max())
    max_cent = float(replay_df["max_centered_score_diff"].max())
    max_pdiff = float(replay_df["max_pair_diff_err"].max())
    max_rdiff = float(replay_df["abs_signed_r_diff"].max())
    assert tot_mism == 0

    lines: list[str] = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Post-hoc $2\times 2$ ablation decoupling Modern-21 ridge residualization ($R$) and score--length penalty ($P$, $\lambda=0.5$) on the existing frozen caches (primary 5-seed GELU). Pooled-24 equal-repository win rates, paired effects (pp, unadjusted 50,000-draw seed-42 24-repository bootstrap 95\% CIs), and Holdout-2 signed score--length Pearson $r$.}",
        r"\label{t:ablation51}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{@{}llcccccccc@{}}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{\textbf{Pooled-24 paired effects (pp)}} & \multicolumn{4}{c}{\textbf{Holdout-2 signed $r$}} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-10}",
        r"\textbf{Encoder} & \textbf{Head} & \textbf{Base / $R$ / $P$ / $R{+}P$} & \textbf{$R{-}$Base} & \textbf{$P{-}$Base} & \textbf{Int.} & \textbf{Base} & \textbf{$R$} & \textbf{$P$} & \textbf{$R{+}P$} \\",
        r"\midrule",
    ]

    for m_idx, (m_key, m_lab) in enumerate(MODELS):
        if m_idx > 0:
            lines.append(r"\addlinespace[2pt]")
        for h_key, h_lab in HEADS:
            w_str = " / ".join(
                f"{float(c_p.loc[(m_key, h_key, c), 'win_rate']):.3f}"
                for c in ("base", "r_only", "p_only", "rp")
            )
            r_b = ct_p.loc[(m_key, h_key, "R_minus_Base")]
            p_b = ct_p.loc[(m_key, h_key, "P_minus_Base")]
            inter = ct_p.loc[(m_key, h_key, "Interaction_RP_R_P_Base")]

            r_cols = " & ".join(
                fmt_r(float(c_h2.loc[(m_key, h_key, c), "signed_r"]))
                for c in ("base", "r_only", "p_only", "rp")
            )

            lines.append(
                f"{m_lab if h_key == 'linear' else ''} & {h_lab} & {w_str} & "
                f"{fmt_ci_pp(float(r_b['diff_win_rate']), float(r_b['ci_lo']), float(r_b['ci_hi']))} & "
                f"{fmt_ci_pp(float(p_b['diff_win_rate']), float(p_b['ci_lo']), float(p_b['ci_hi']))} & "
                f"{fmt_ci_pp(float(inter['diff_win_rate']), float(inter['ci_lo']), float(inter['ci_hi']))} & "
                f"{r_cols} \\\\"
            )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]\scriptsize",
        (
            r"\item All parameters (Modern-21 ridge $\alpha=1$, standardization, PCA-32, and five-seed heads, seeds 42--46) "
            r"are fitted strictly on Modern-21 (200 pairs) using the exact frozen single-prefix caches (41.6\%--99.7\% H2 truncation); "
            r"Holdout-1 and Holdout-2 were previously inspected, making this a post-hoc diagnostic rather than a fresh validation, "
            r"truncation control, or causal test. Win rates are equal-repository means across all 24 external repositories (240 pairs; "
            r"zero ties in all 40 pooled cells). Int.\ denotes $(R{+}P)-R-P+\text{Base}$; adding $P$ atop $R$ ($R{+}P-R$) yields "
            r"0.00~pp in 9/10 heads and $+0.42$~pp ($[0.00, +1.25]$) in Qwen 3B MLP, while $R{+}P-P$ spans $-4.58$ to $+2.08$~pp "
            r"(only CodeT5+ MLP excludes zero on Pooled-24: $-4.58$~pp, $[-8.75, -0.42]$). Replay against archived Base and $R{+}P$ "
            f"yields 0/4,800 external win mismatches (observed approximately additive raw uncentered score shift under $R{{+}}P$ up to "
            f"${fmt_sci_ceil_tex(max_raw)}$, mechanism unverified; centered score diff $\\le {fmt_sci_ceil_tex(max_cent)}$; "
            f"pair-diff error $\\le {fmt_sci_ceil_tex(max_pdiff)}$; signed $r$ diff $\\le {fmt_sci_ceil_tex(max_rdiff)}$); archived tables are "
            r"preserved untouched and all paired effects are computed within the common rerun. Complete H1, H2, and Pooled-24 four-cell "
            r"tables, all five paired effects, and replay ledgers are bundled in the replication package."
        ),
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table*}",
    ])

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ev = Path(__file__).resolve().parent
    pairs_path = ev / "ablation51_pairs.csv"
    meta_path = ev / "ablation51_meta.json"
    proto_path = ev / "ablation51_protocol.txt"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert sha256_file(proto_path) == meta["protocol_sha256"], "Protocol SHA-256 mismatch"
    assert sha256_file(pairs_path) == meta["outputs"]["ablation51_pairs_csv_sha256"], "Pairs CSV SHA-256 mismatch"
    for rel_p2, expected_h in meta["bundled_phase2_hashes"].items():
        assert sha256_file(ev / rel_p2) == expected_h, f"Bundled Phase-2 SHA-256 mismatch: {rel_p2}"

    df = pd.read_csv(pairs_path, float_precision="round_trip")
    assert len(df) == 2400, len(df)
    assert set(df["cohort"]) == {"H1", "H2"}
    assert set(df["model"]) == set(MODEL_KEYS)
    assert set(df["head"]) == {"linear", "mlp"}
    assert np.isfinite(df.select_dtypes("number")).all().all()

    # Independently recompute pair wins from raw frozen sb/sc and verify bit-for-bit equality
    for cond_name, _, _ in CONDS:
        recomp = pair_win(df[f"{cond_name}_sb"].to_numpy(dtype=np.float64), df[f"{cond_name}_sc"].to_numpy(dtype=np.float64))
        assert np.array_equal(recomp, df[f"{cond_name}_win"].to_numpy(dtype=np.float64)), cond_name

    # Load bundled archived Phase-2 pair scores for independent replay verification
    archived_by_model: dict[str, dict[str, pd.DataFrame]] = {}
    for m_key in MODEL_KEYS:
        h1_ref = pd.read_csv(ev / "inputs" / "phase2" / f"pair_scores_holdout1_{m_key}.csv", float_precision="round_trip").set_index("pair_id")
        h2_ref = pd.read_csv(ev / "inputs" / "phase2" / f"pair_scores_holdout2_{m_key}.csv", float_precision="round_trip").set_index("pair_id")
        archived_by_model[m_key] = {
            "H1": h1_ref,
            "H2": h2_ref,
            "Pooled": pd.concat([h1_ref, h2_ref], axis=0),
        }

    # Synchronized repository-cluster bootstrap draws per scope (lexicographically sorted repos)
    scope_frames: dict[str, pd.DataFrame] = {
        "Pooled": df,
        "H2": df[df["cohort"] == "H2"],
        "H1": df[df["cohort"] == "H1"],
    }
    scope_repos: dict[str, list[str]] = {}
    scope_draws: dict[str, np.ndarray] = {}
    for sc in SCOPES:
        repos_sorted = sorted(scope_frames[sc]["repo"].unique().tolist())
        expected_k = {"Pooled": 24, "H2": 16, "H1": 8}[sc]
        assert len(repos_sorted) == expected_k, (sc, len(repos_sorted))
        scope_repos[sc] = repos_sorted
        scope_draws[sc] = np.random.default_rng(SEED).integers(expected_k, size=(REPS, expected_k))

    cell_rows: list[dict[str, object]] = []
    contrast_rows: list[dict[str, object]] = []
    replay_rows: list[dict[str, object]] = []

    for sc in SCOPES:
        sub_sc = scope_frames[sc]
        repos_sorted = scope_repos[sc]
        draw_idx = scope_draws[sc]
        expected_n = {"Pooled": 240, "H2": 160, "H1": 80}[sc]

        for m_key in MODEL_KEYS:
            for h_key, _ in HEADS:
                g = sub_sc[(sub_sc["model"] == m_key) & (sub_sc["head"] == h_key)].copy()
                assert len(g) == expected_n, (sc, m_key, h_key, len(g))
                assert g["pair_id"].is_unique
                assert (g.groupby("repo").size() == 10).all()
                assert (g.groupby("repo")["buggy_is_shorter"].sum() == 5).all()

                log_sloc = np.log(
                    np.concatenate([g["sloc_buggy"].to_numpy(dtype=np.float64), g["sloc_clean"].to_numpy(dtype=np.float64)])
                )
                shorter_mask = g["buggy_is_shorter"].to_numpy() == 1
                longer_mask = ~shorter_mask

                cell_r: dict[str, float] = {}
                cell_r2: dict[str, float] = {}
                win_vecs: dict[str, np.ndarray] = {}

                for cond_name, r_on, p_on in CONDS:
                    sb = g[f"{cond_name}_sb"].to_numpy(dtype=np.float64)
                    sc_arr = g[f"{cond_name}_sc"].to_numpy(dtype=np.float64)
                    w = g[f"{cond_name}_win"].to_numpy(dtype=np.float64)
                    win_vecs[cond_name] = w

                    rv = repo_means(g, w, repos_sorted)
                    est, lo, hi = bootstrap_ci(rv, draw_idx)
                    # Verify equal-repo mean equals pair-weighted mean (10 pairs per repo)
                    assert abs(est - float(np.mean(w))) < 1e-14, (sc, m_key, h_key, cond_name)

                    ties_exact = int(np.sum(sb == sc_arr))
                    ties_1e12 = int(np.sum(np.abs(sb - sc_arr) <= 1e-12))

                    concat_scores = np.concatenate([sb, sc_arr])
                    r_val = float(np.corrcoef(log_sloc, concat_scores)[0, 1])
                    r_py = pure_python_pearson(log_sloc.tolist(), concat_scores.tolist())
                    assert abs(r_val - r_py) < 1e-13, (sc, m_key, h_key, cond_name, r_val, r_py)
                    r2_val = r_val * r_val
                    cell_r[cond_name] = r_val
                    cell_r2[cond_name] = r2_val

                    cell_rows.append(
                        {
                            "scope": sc,
                            "model": m_key,
                            "head": h_key,
                            "condition": cond_name,
                            "r_on": r_on,
                            "p_on": p_on,
                            "n_pairs": expected_n,
                            "n_repos": len(repos_sorted),
                            "win_rate": est,
                            "ci_lo": lo,
                            "ci_hi": hi,
                            "shorter_win_rate": float(np.mean(w[shorter_mask])),
                            "longer_win_rate": float(np.mean(w[longer_mask])),
                            "n_ties_exact": ties_exact,
                            "n_ties_1e12": ties_1e12,
                            "signed_r": r_val,
                            "r2": r2_val,
                            "sign_neg": int(r_val < 0.0),
                        }
                    )

                # Five paired contrasts within common rerun
                contrast_defs = [
                    ("R_minus_Base", win_vecs["r_only"] - win_vecs["base"], cell_r["r_only"] - cell_r["base"], cell_r2["r_only"] - cell_r2["base"]),
                    ("P_minus_Base", win_vecs["p_only"] - win_vecs["base"], cell_r["p_only"] - cell_r["base"], cell_r2["p_only"] - cell_r2["base"]),
                    ("RP_minus_R", win_vecs["rp"] - win_vecs["r_only"], cell_r["rp"] - cell_r["r_only"], cell_r2["rp"] - cell_r2["r_only"]),
                    ("RP_minus_P", win_vecs["rp"] - win_vecs["p_only"], cell_r["rp"] - cell_r["p_only"], cell_r2["rp"] - cell_r2["p_only"]),
                    (
                        "Interaction_RP_R_P_Base",
                        win_vecs["rp"] - win_vecs["r_only"] - win_vecs["p_only"] + win_vecs["base"],
                        (cell_r["rp"] - cell_r["r_only"]) - (cell_r["p_only"] - cell_r["base"]),
                        (cell_r2["rp"] - cell_r2["r_only"]) - (cell_r2["p_only"] - cell_r2["base"]),
                    ),
                ]
                for c_name, d_vec, dr, dr2 in contrast_defs:
                    rv_d = repo_means(g, d_vec, repos_sorted)
                    est_d, lo_d, hi_d = bootstrap_ci(rv_d, draw_idx)
                    contrast_rows.append(
                        {
                            "scope": sc,
                            "model": m_key,
                            "head": h_key,
                            "contrast": c_name,
                            "n_pairs": expected_n,
                            "n_repos": len(repos_sorted),
                            "diff_win_rate": est_d,
                            "ci_lo": lo_d,
                            "ci_hi": hi_d,
                            "diff_pp": 100.0 * est_d,
                            "ci_lo_pp": 100.0 * lo_d,
                            "ci_hi_pp": 100.0 * hi_d,
                            "ci_spans_zero": int(lo_d <= 0.0 <= hi_d),
                            "n_pair_pos": int(np.sum(d_vec > 1e-12)),
                            "n_pair_neg": int(np.sum(d_vec < -1e-12)),
                            "delta_signed_r": dr,
                            "delta_r2": dr2,
                        }
                    )

                # Replay check against bundled archived inputs/phase2/ (base and rp)
                ref = archived_by_model[m_key][sc].loc[g["pair_id"].to_numpy()]
                assert (ref["repo"].to_numpy() == g["repo"].to_numpy()).all()
                assert (ref["sloc_buggy"].to_numpy() == g["sloc_buggy"].to_numpy()).all()
                assert (ref["sloc_clean"].to_numpy() == g["sloc_clean"].to_numpy()).all()
                for cond_name in ("base", "rp"):
                    prefix = f"primary_{h_key}_{cond_name}"
                    sb = g[f"{cond_name}_sb"].to_numpy(dtype=np.float64)
                    sc_arr = g[f"{cond_name}_sc"].to_numpy(dtype=np.float64)
                    w = g[f"{cond_name}_win"].to_numpy(dtype=np.float64)
                    ref_sb = ref[f"{prefix}_sb"].to_numpy(dtype=np.float64)
                    ref_sc = ref[f"{prefix}_sc"].to_numpy(dtype=np.float64)
                    ref_w = ref[prefix].to_numpy(dtype=np.float64)

                    all_diff = np.concatenate([sb - ref_sb, sc_arr - ref_sc])
                    pair_diff_err = np.abs((sb - sc_arr) - (ref_sb - ref_sc))
                    r_arch = float(np.corrcoef(log_sloc, np.concatenate([ref_sb, ref_sc]))[0, 1])
                    r_new = cell_r[cond_name]

                    replay_rows.append(
                        {
                            "scope": sc,
                            "model": m_key,
                            "head": h_key,
                            "condition": cond_name,
                            "n_pairs": expected_n,
                            "n_repos": len(repos_sorted),
                            "rerun_win_rate": float(np.mean(w)),
                            "archived_win_rate": float(np.mean(ref_w)),
                            "win_rate_diff": float(np.mean(w) - np.mean(ref_w)),
                            "n_win_mismatches": int(np.sum(w != ref_w)),
                            "max_abs_score_diff": float(np.max(np.abs(all_diff))),
                            "mean_score_shift": float(np.mean(all_diff)),
                            "max_centered_score_diff": float(np.max(np.abs(all_diff - np.mean(all_diff)))),
                            "max_pair_diff_err": float(np.max(pair_diff_err)),
                            "rerun_signed_r": r_new,
                            "archived_signed_r": r_arch,
                            "abs_signed_r_diff": abs(r_new - r_arch),
                            "abs_r2_diff": abs(r_new * r_new - r_arch * r_arch),
                        }
                    )

    cells_df = pd.DataFrame(cell_rows)
    contrasts_df = pd.DataFrame(contrast_rows)
    replay_df = pd.DataFrame(replay_rows)

    assert len(cells_df) == 120, len(cells_df)
    assert len(contrasts_df) == 150, len(contrasts_df)
    assert len(replay_df) == 60, len(replay_df)

    cells_df.to_csv(ev / "ablation51_cells.csv", index=False)
    contrasts_df.to_csv(ev / "ablation51_contrasts.csv", index=False)
    replay_df.to_csv(ev / "ablation51_replay.csv", index=False)

    build_table_tex(cells_df, contrasts_df, replay_df, ev.parent / "generated" / "ablation51.tex")
    print(
        f"Rebuilt ablation51_cells.csv ({len(cells_df)}), ablation51_contrasts.csv ({len(contrasts_df)}), "
        f"ablation51_replay.csv ({len(replay_df)}), and ../generated/ablation51.tex. "
        f"Replay mismatches={int(replay_df['n_win_mismatches'].sum())}, "
        f"max_raw_err={float(replay_df['max_abs_score_diff'].max()):.4e}, "
        f"max_centered_err={float(replay_df['max_centered_score_diff'].max()):.4e}"
    )


if __name__ == "__main__":
    main()
