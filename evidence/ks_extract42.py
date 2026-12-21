"""Optional external extraction script for ks_edges42.csv (v42).

Extracts the anonymous 2,916-edge KS Nam historical per-edge table
(`source`, `target`, `ks_fallback`, `HDP_KS_Nam_auc_paired`) from the external
frozen `step1_all2all_directed_pairs.csv` (expected SHA-256:
2C55E16C6A56033B0DDAC39AEEA148D0B7649CFCBE3FD6A487FECCDF87209A2A), removing the
six same-parent Apache Lucene directed edges under the corrected 39-parent
mapping.

No external raw table or local user paths are bundled or hardcoded.

Usage (from source/evidence/):
    python -X utf8 -B ks_extract42.py --step1 <path-to-step1_all2all_directed_pairs.csv>

Add --out <path.csv> to write the extracted CSV elsewhere, or keep the default
verification against bundled ks_edges42.csv (pass --no-verify-bundled to skip
comparison, or --skip-sha256 to skip the external source digest check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

EXPECTED_STEP1_SHA256 = "2c55e16c6a56033b0ddac39aeea148d0b7649cfcbe3fd6a487feccdf87209a2a"
REQUIRED_COLS = ["source", "target", "ks_fallback", "HDP_KS_Nam_auc_paired"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_ks_edges(step1_path: Path, evidence_dir: Path, verify_sha256: bool = True) -> pd.DataFrame:
    if not step1_path.is_file():
        raise FileNotFoundError(f"External step1 CSV not found: {step1_path}")

    actual_sha = sha256_file(step1_path).lower()
    if verify_sha256 and actual_sha != EXPECTED_STEP1_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {step1_path.name}: got {actual_sha}, expected {EXPECTED_STEP1_SHA256}"
        )

    manifest_path = evidence_dir / "inputs/p04/p0_4_rerun_manifest_sha256.json"
    pm: dict[str, str] = json.loads(manifest_path.read_text(encoding="utf8"))["corrected_parent_mapping"]
    assert len(pm) == 75 and len(set(pm.values())) == 39

    elig_path = evidence_dir / "eligibility.csv"
    if elig_path.is_file():
        elig_pm = pd.read_csv(elig_path, index_col=0)["parent"].to_dict()
        assert elig_pm == pm, "Parent mapping mismatch between eligibility.csv and manifest"

    d = pd.read_csv(step1_path, float_precision="round_trip")
    for k in ("source", "target"):
        d[k] = d[f"{k}_family"].astype(str) + "/" + d[f"{k}_project"].astype(str)
        assert d[k].isin(pm).all(), f"Unknown {k} dataset in step1 CSV"

    assert len(d) == 2922, f"Expected 2,922 raw directed edges, got {len(d)}"
    assert not d.duplicated(["source", "target"]).any(), "Duplicate directed edges in step1 CSV"

    same_parent = d["source"].map(pm) == d["target"].map(pm)
    assert int(same_parent.sum()) == 6, f"Expected 6 same-parent Lucene edges, got {int(same_parent.sum())}"

    d = d.loc[~same_parent, REQUIRED_COLS].reset_index(drop=True)
    assert len(d) == 2916, f"Expected 2,916 valid directed edges, got {len(d)}"
    assert (d["source"].str.split("/").str[0] != d["target"].str.split("/").str[0]).all()
    assert (d["source"].map(pm) != d["target"].map(pm)).all()
    assert d["ks_fallback"].isin([0, 1]).all()
    assert int(d["ks_fallback"].sum()) == 1937, f"Expected 1,937 fallbacks, got {int(d['ks_fallback'].sum())}"
    assert int((d["ks_fallback"] == 0).sum()) == 979

    non_fb = d.loc[d["ks_fallback"] == 0]
    assert int(non_fb["target"].nunique()) == 74
    assert int(non_fb["target"].map(pm).nunique()) == 38
    return d


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--step1",
        type=Path,
        required=True,
        help="Path to external frozen step1_all2all_directed_pairs.csv.",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=here,
        help="Path to the bundled evidence directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output CSV path for the extracted 2,916-edge table.",
    )
    parser.add_argument(
        "--no-verify-bundled",
        action="store_true",
        help="Skip comparison against bundled ks_edges42.csv.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 verification of the input step1 CSV.",
    )
    args = parser.parse_args()

    ev = args.evidence.resolve()
    out_df = extract_ks_edges(args.step1.resolve(), ev, verify_sha256=not args.skip_sha256)

    if not args.no_verify_bundled:
        bundled = pd.read_csv(ev / "ks_edges42.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(out_df, bundled, check_exact=True)
        print(
            "Verified exact agreement with bundled ks_edges42.csv "
            "(2,916 valid edges; 1,937 fallback; 979 non-fallback across 74 targets / 38 parents)."
        )

    if args.out is not None:
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"Wrote {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
