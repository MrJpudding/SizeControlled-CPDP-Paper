"""Optional external reconstruction script for feature_groups.npz and features_check.csv.

Rebuilds anonymous within-release exact cleaned-feature-vector group IDs (positive-LOC
rows, cleaned numeric features plus LOC, exact column-by-column equality within each
release) from the external 75-release raw CSV directory and the original loader module
(`run_ccfa_step1_all2all.py`).

No raw CSV files or local user paths are bundled or hardcoded.

Usage (from source/evidence/):
    python -X utf8 -B features_rebuild.py --raw <raw-75-csv-root> --loader <path-to-run_ccfa_step1_all2all.py>

Add --out <dir> to write regenerated files elsewhere, or --verify-bundled (default)
to compare regenerated arrays and SHA-256 digests against the bundled
feature_groups.npz and features_check.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import runpy
from pathlib import Path
import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="Root directory containing the five external family folders (AEEEM, NASA, PROMISE, RELINK, SOFTLAB).",
    )
    parser.add_argument(
        "--loader",
        type=Path,
        default=None,
        help="Path to external run_ccfa_step1_all2all.py (defaults to <raw>/ccfa_step1_outputs/run_ccfa_step1_all2all.py).",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=here,
        help="Path to the bundled evidence directory containing modules.npz and stage1_matched_pairs_detail.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output directory to write regenerated features_check.csv and feature_groups.npz.",
    )
    parser.add_argument(
        "--no-verify-bundled",
        action="store_true",
        help="Skip comparison against bundled feature_groups.npz and features_check.csv.",
    )
    args = parser.parse_args()

    raw = args.raw.resolve()
    loader_path = (
        args.loader.resolve()
        if args.loader is not None
        else (raw / "ccfa_step1_outputs" / "run_ccfa_step1_all2all.py").resolve()
    )
    ev = args.evidence.resolve()

    if not raw.is_dir():
        raise FileNotFoundError(f"External raw directory not found: {raw}")
    if not loader_path.is_file():
        raise FileNotFoundError(f"Original loader script not found: {loader_path}")

    loader = runpy.run_path(str(loader_path))
    pairs_path = ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv"
    pairs = pd.read_csv(pairs_path, float_precision="round_trip")
    modules = np.load(ev / "modules.npz")

    out_rows = []
    ids: dict[str, np.ndarray] = {}
    for (fam, pr), g in pairs.groupby(["family", "project"], sort=True):
        csv_path = raw / fam / f"{pr}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing external release CSV: {fam}/{pr}.csv")
        df = pd.read_csv(csv_path)
        loc_col, bug_col, _ = loader["resolve_loc_bug_columns"](fam, df.columns, pr)
        df, bug_col, _ = loader["maybe_repair_nasa_jm1_headers"](df, fam, pr, bug_col)
        loc_col, bug_col, _ = loader["resolve_loc_bug_columns"](fam, df.columns, pr)
        name_col = loader["detect_name_col"](df, loc_col, bug_col)

        y = loader["parse_binary_label"](df[bug_col])
        loc = pd.to_numeric(df[loc_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        ok = loc > 0
        df = df.loc[ok].reset_index(drop=True)
        loc, y = loc[ok], y[ok]

        key = f"{fam}/{pr}"
        assert np.array_equal(modules[f"{key}/y"].ravel(), y), f"Label mismatch: {key}"
        assert np.array_equal(modules[f"{key}/ManualDown_Size"].ravel(), loc), f"LOC mismatch: {key}"

        x, _cols = loader["extract_clean_features"](df, loc_col, bug_col, name_col)
        X = np.column_stack((loc, x.to_numpy(dtype=float)))
        assert np.isfinite(X).all(), f"Non-finite cleaned feature in {key}"
        _, idx = np.unique(X, axis=0, return_inverse=True)
        idx = idx.ravel().astype(np.int32)

        u = g["pos_row_idx"].to_numpy(dtype=np.int64)
        v = g["neg_row_idx"].to_numpy(dtype=np.int64)
        assert (y[u] == 1).all() and (y[v] == 0).all(), f"Matched label mismatch: {key}"

        mix = np.intersect1d(idx[y == 1], idx[y == 0])
        ids[key] = idx
        out_rows.append(
            [
                key,
                int(len(y)),
                int(X.shape[1]),
                int(len(mix)),
                int(np.isin(idx, mix).sum()),
                int(len(g)),
                int((idx[u] == idx[v]).sum()),
                sha256_file(csv_path),
            ]
        )

    table = pd.DataFrame(
        out_rows,
        columns=["target", "n", "width", "mixed_groups", "mixed_rows", "pairs", "identical_pairs", "sha256"],
    )
    assert len(table) == 75 and int(table["pairs"].sum()) == 15428

    if not args.no_verify_bundled:
        bundled_csv = pd.read_csv(ev / "features_check.csv")
        pd.testing.assert_frame_equal(table, bundled_csv, check_exact=True)
        bundled_npz = np.load(ev / "feature_groups.npz")
        assert set(bundled_npz.files) == set(ids.keys())
        for k, arr in ids.items():
            assert np.array_equal(bundled_npz[k], arr), f"Group ID mismatch: {k}"
        print("Verified exact agreement with bundled features_check.csv and feature_groups.npz across all 75 releases.")

    if args.out is not None:
        out_dir = args.out.resolve()
        assert out_dir != raw, "Refusing to write inside raw directory"
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / "features_check.csv", index=False)
        np.savez_compressed(out_dir / "feature_groups.npz", **ids)
        print(f"Wrote regenerated features_check.csv and feature_groups.npz to {out_dir}")


if __name__ == "__main__":
    main()
