"""Exploratory four-stage (A/E/B/C) decomposition on the four Apache Lucene targets.

Reads local modules.npz (labels and lengths), frozen matched pairs, and archived
post-removal paired accuracies from this evidence directory, plus the external
P0_4_local_rerun/affected_4targets_ensemble_scores.npz passed on the CLI.
Verifies the external file's SHA-256 checksum and checks all 112 paired-stage
values (C) against inputs/p04/affected_4targets_before_after.csv.

Usage (from source/evidence/):
  python -X utf8 -B lucene_stages.py /path/to/affected_4targets_ensemble_scores.npz
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd
import scipy.stats as st

EXPECTED_SCORES_SHA256 = "0787a9101f3b728f5c619ebc83e4d803358bdce60809d323a709b74d47deff26"
LUCENE_TARGETS = [
    "AEEEM/LC",
    "PROMISE/lucene-2.0",
    "PROMISE/lucene-2.2",
    "PROMISE/lucene-2.4",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    return float(
        st.mannwhitneyu(pos_scores, neg_scores, method="asymptotic").statistic
        / (len(pos_scores) * len(neg_scores))
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute exploratory A/E/B/C four-stage scores for 28 methods on 4 Lucene releases."
    )
    parser.add_argument(
        "scores_npz",
        type=Path,
        help="Path to external P0_4_local_rerun/affected_4targets_ensemble_scores.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: lucene_stages.csv in this script's directory)",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    scores_path = args.scores_npz.resolve()
    if not scores_path.is_file():
        raise FileNotFoundError(f"External scores archive not found: {scores_path}")

    actual_sha = sha256_file(scores_path)
    if actual_sha != EXPECTED_SCORES_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {scores_path.name}: "
            f"expected {EXPECTED_SCORES_SHA256}, got {actual_sha}"
        )

    modules = np.load(here / "modules.npz")
    scores_npz = np.load(scores_path)
    pairs = pd.read_csv(
        here / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv",
        float_precision="round_trip",
    )
    archived = pd.read_csv(
        here / "inputs/p04/affected_4targets_before_after.csv",
        float_precision="round_trip",
    )

    methods = sorted(archived["method"].unique())
    assert len(methods) == 28, f"Expected 28 methods, got {len(methods)}"
    arch_map = archived.set_index(["target", "method"])["after_paired"].to_dict()
    assert len(arch_map) == 112, f"Expected 112 archived cells, got {len(arch_map)}"

    per_target_rows = []
    for target in LUCENE_TARGETS:
        fam, proj = target.split("/", 1)
        g = pairs[(pairs["family"] == fam) & (pairs["project"] == proj)]
        pos_idx = g["pos_row_idx"].to_numpy()
        neg_idx = g["neg_row_idx"].to_numpy()

        loc = modules[f"{target}/ManualDown_Size"].ravel()
        y = modules[f"{target}/y"].ravel()
        assert (y[pos_idx] == 1).all() and (y[neg_idx] == 0).all()
        assert np.array_equal(loc[pos_idx], g["loc_pos"].to_numpy())
        assert np.array_equal(loc[neg_idx], g["loc_neg"].to_numpy())

        # Eligibility definition matching review22.py (10% smaller-denominator caliper, loc > 0)
        pos_pos = np.where((y == 1) & (loc > 0))[0]
        neg_pos = np.where((y == 0) & (loc > 0))[0]
        neg_sorted = neg_pos[loc[neg_pos].argsort()]
        q = loc[neg_sorted]
        lo = np.searchsorted(q * 11, loc[pos_pos] * 10)
        hi = np.searchsorted(q * 10, loc[pos_pos] * 11, "right")
        elig_pos = pos_pos[lo < hi]
        elig_neg = neg_sorted[
            np.cumsum(
                np.bincount(lo, minlength=len(q) + 1)
                - np.bincount(hi, minlength=len(q) + 1)
            )[:-1]
            > 0
        ]
        assert set(pos_idx) <= set(elig_pos) and set(neg_idx) <= set(elig_neg)

        all_pos = np.where(y == 1)[0]
        all_neg = np.where(y == 0)[0]

        for method in methods:
            key = f"{target}/{method}/after"
            sc = np.asarray(scores_npz[key], dtype=np.float64).ravel()
            assert len(sc) == len(y), f"Length mismatch for {key}"
            if method in {"ManualDown_Size", "TargetOnly_MeanRank", "HDP_Random_LR"}:
                assert np.array_equal(sc, modules[f"{target}/{method}"].ravel()), (
                    f"Vector mismatch with modules.npz for {target}/{method}"
                )

            val_a = auc(sc[all_pos], sc[all_neg])
            val_e = auc(sc[elig_pos], sc[elig_neg])
            val_b = auc(sc[pos_idx], sc[neg_idx])
            val_c = float(np.mean(0.5 + 0.5 * np.sign(sc[pos_idx] - sc[neg_idx])))
            arch_c = float(arch_map[(target, method)])
            diff_c = abs(val_c - arch_c)
            assert diff_c <= 1e-12, (
                f"C mismatch for {target}/{method}: {val_c} vs {arch_c} (diff={diff_c})"
            )

            per_target_rows.append(
                {
                    "scope": "target_release",
                    "target": target,
                    "method": method,
                    "n_files": int(len(y)),
                    "n_pos": int(len(all_pos)),
                    "n_neg": int(len(all_neg)),
                    "n_elig_pos": int(len(elig_pos)),
                    "n_elig_neg": int(len(elig_neg)),
                    "n_pairs": int(len(pos_idx)),
                    "A": val_a,
                    "E": val_e,
                    "B": val_b,
                    "C": val_c,
                    "E_minus_A": val_e - val_a,
                    "B_minus_E": val_b - val_e,
                    "C_minus_B": val_c - val_b,
                    "archived_after_paired": arch_c,
                    "abs_diff_C": diff_c,
                }
            )

    df_target = pd.DataFrame(per_target_rows)
    assert len(df_target) == 112

    mean_rows = []
    for method, grp in df_target.groupby("method", sort=True):
        assert len(grp) == 4
        val_a = float(grp["A"].mean())
        val_e = float(grp["E"].mean())
        val_b = float(grp["B"].mean())
        val_c = float(grp["C"].mean())
        arch_c = float(grp["archived_after_paired"].mean())
        mean_rows.append(
            {
                "scope": "lucene_4release_equal_mean",
                "target": "apache_lucene_4release_mean",
                "method": method,
                "n_files": int(grp["n_files"].sum()),
                "n_pos": int(grp["n_pos"].sum()),
                "n_neg": int(grp["n_neg"].sum()),
                "n_elig_pos": int(grp["n_elig_pos"].sum()),
                "n_elig_neg": int(grp["n_elig_neg"].sum()),
                "n_pairs": int(grp["n_pairs"].sum()),
                "A": val_a,
                "E": val_e,
                "B": val_b,
                "C": val_c,
                "E_minus_A": val_e - val_a,
                "B_minus_E": val_b - val_e,
                "C_minus_B": val_c - val_b,
                "archived_after_paired": arch_c,
                "abs_diff_C": abs(val_c - arch_c),
            }
        )

    df_mean = pd.DataFrame(mean_rows)
    assert len(df_mean) == 28

    out_df = pd.concat([df_target, df_mean], ignore_index=True)
    out_path = args.output if args.output is not None else (here / "lucene_stages.csv")
    out_df.to_csv(out_path, index=False)

    max_diff = float(df_target["abs_diff_C"].max())
    neg_cb = df_mean[df_mean["C_minus_B"] < 0].sort_values("C_minus_B")
    sr = df_mean[df_mean["method"] == "HDP_SizeResidual_TCA"].iloc[0]

    print(f"SHA-256 verified: {actual_sha}")
    print(f"Wrote {out_path} ({len(df_target)} per-target + {len(df_mean)} equal-mean = {len(out_df)} rows)")
    print(f"All 112 C values verified against affected_4targets_before_after.csv (max_abs_diff={max_diff:.3e})")
    print(
        f"SizeResidual TCA (4-release equal mean): "
        f"A={sr['A']:.4f}, E={sr['E']:.4f}, B={sr['B']:.4f}, C={sr['C']:.4f}"
    )
    print(f"Methods with C < B on 4-release equal mean ({len(neg_cb)}):")
    for row in neg_cb.itertuples():
        print(
            f"  {row.method:25s} A={row.A:.4f} E={row.E:.4f} B={row.B:.4f} C={row.C:.4f} "
            f"C-B={100*row.C_minus_B:+.2f} pp"
        )


if __name__ == "__main__":
    main()
