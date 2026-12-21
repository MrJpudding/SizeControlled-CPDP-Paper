"""Optional external extraction script for source_ranks38.npz and source_ranks38_check.csv.

Reads the 75 external per-target refit caches (`<family>__<project>.npz` produced by
`refit25.py`) read-only, strictly excludes any same-family or same-parent directed edges
under the corrected 39-parent mapping, verifies all 2,916 valid directed edges per method
(source set, full-module vector length, finiteness, and exact bit-for-bit full-module
reproduction of bundled `additional25.npz`), and extracts a compact anonymous double-
precision archive of the matched-pair endpoints (`pos_row_idx`, `neg_row_idx`) across all
15,428 frozen pairs in original source storage order.

No external refit caches or local user paths are bundled or hardcoded.

Usage (from source/evidence/):
    python -X utf8 -B source_extract38.py --refits <path-to-75-refit-npz-dir>

Add --out <dir> to write regenerated files elsewhere, or omit --no-verify-bundled
(default) to verify exact array and manifest agreement against the bundled
source_ranks38.npz and source_ranks38_check.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS = (
    "HDP_PCA",
    "HDP_CORAL",
    "HDP_KS_Nam",
    "HDP_Random_SignFlip_LR",
)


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
        "--refits",
        type=Path,
        required=True,
        help="Read-only directory containing the 75 external <family>__<project>.npz refit caches.",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=here,
        help="Path to the bundled evidence directory containing modules.npz, additional25.npz, and frozen inputs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output directory to write source_ranks38.npz and source_ranks38_check.csv.",
    )
    parser.add_argument(
        "--no-verify-bundled",
        action="store_true",
        help="Skip comparison against bundled source_ranks38.npz and source_ranks38_check.csv.",
    )
    args = parser.parse_args()

    refits_dir = args.refits.resolve()
    ev = args.evidence.resolve()
    if not refits_dir.is_dir():
        raise FileNotFoundError(f"External refits directory not found: {refits_dir}")

    manifest_path = ev / "inputs/p04/p0_4_rerun_manifest_sha256.json"
    pairs_path = ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv"
    pm: dict[str, str] = json.loads(manifest_path.read_text(encoding="utf8"))["corrected_parent_mapping"]
    assert len(pm) == 75 and len(set(pm.values())) == 39

    pairs = pd.read_csv(pairs_path, float_precision="round_trip")
    assert len(pairs) == 15428
    pair_groups = {
        f"{fam}/{prj}": g.reset_index(drop=True)
        for (fam, prj), g in pairs.groupby(["family", "project"], sort=True)
    }
    targets = sorted(pm.keys())
    assert sorted(pair_groups.keys()) == targets

    modules = np.load(ev / "modules.npz")
    add25 = np.load(ev / "additional25.npz")

    ext_hashes_path = refits_dir / "hashes.json"
    ext_hashes = (
        json.loads(ext_hashes_path.read_text(encoding="utf-8-sig"))
        if ext_hashes_path.is_file()
        else None
    )

    total_valid_edges = {m: 0 for m in METHODS}
    total_same_parent_excluded = {m: 0 for m in METHODS}
    total_same_family_excluded = {m: 0 for m in METHODS}

    pack: dict[str, np.ndarray] = {"__methods__": np.array(METHODS, dtype="U")}
    check_rows: list[dict[str, object]] = []

    for t in targets:
        fam, prj = t.split("/", 1)
        cache_name = f"{fam}__{prj}.npz"
        cache_path = refits_dir / cache_name
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing external refit cache: {cache_name}")

        cache_digest = sha256_file(cache_path)
        if ext_hashes is not None and cache_name in ext_hashes:
            assert ext_hashes[cache_name] == cache_digest, f"External hashes.json mismatch: {cache_name}"

        y_mod = modules[f"{t}/y"].ravel()
        y_add = add25[f"{t}/y"].ravel()
        assert np.array_equal(y_mod, y_add), f"Label mismatch between modules.npz and additional25.npz: {t}"
        n_modules = int(len(y_mod))

        g = pair_groups[t]
        h = g["pos_row_idx"].to_numpy(dtype=np.int64)
        u = g["neg_row_idx"].to_numpy(dtype=np.int64)
        m_pairs = int(len(h))
        assert (y_mod[h] == 1).all() and (y_mod[u] == 0).all(), f"Matched label mismatch: {t}"

        expected_sources = {
            s for s in targets if s.split("/", 1)[0] != fam and pm[s] != pm[t]
        }
        expected_src_parents = {pm[s] for s in expected_sources}

        with np.load(cache_path) as z:
            by_method: dict[str, list[tuple[str, str]]] = {m: [] for m in METHODS}
            for k in z.files:
                m_name, src_key = k.split("/", 1)
                if m_name not in by_method:
                    raise ValueError(f"Unexpected method key {k!r} in {cache_name}")
                by_method[m_name].append((src_key, k))

            raw_counts = []
            excl_sp_counts = []
            valid_src_orders: list[list[str]] = []
            max_mod_diffs: dict[str, float] = {}
            endpoint_arrays: list[np.ndarray] = []

            for m in METHODS:
                raw_list = by_method[m]
                raw_counts.append(len(raw_list))
                valid_list: list[tuple[str, str]] = []
                n_sp_excl = 0
                for src_key, k in raw_list:
                    src_fam = src_key.split("/", 1)[0]
                    if src_fam == fam:
                        total_same_family_excluded[m] += 1
                        continue
                    if pm[src_key] == pm[t]:
                        n_sp_excl += 1
                        total_same_parent_excluded[m] += 1
                        continue
                    valid_list.append((src_key, k))
                excl_sp_counts.append(n_sp_excl)

                src_names = [s for s, _ in valid_list]
                assert len(src_names) == len(set(src_names)), f"Duplicate source in {t} / {m}"
                assert set(src_names) == expected_sources, (
                    f"Source set mismatch for {t} / {m}: "
                    f"missing={expected_sources - set(src_names)}, extra={set(src_names) - expected_sources}"
                )
                valid_src_orders.append(src_names)
                total_valid_edges[m] += len(src_names)

                # Accumulate in exact refit25.py storage order and verify full-module agreement
                acc = np.zeros(n_modules, dtype=np.float64)
                ep = np.empty((len(valid_list), 2, m_pairs), dtype=np.float64)
                for si, (_, k) in enumerate(valid_list):
                    vec = np.asarray(z[k], dtype=np.float64)
                    if vec.shape != (n_modules,):
                        raise ValueError(f"Vector length mismatch for {t}/{k}: {vec.shape} != ({n_modules},)")
                    if not np.isfinite(vec).all():
                        raise ValueError(f"Non-finite percentile rank in {t}/{k}")
                    if float(vec.min()) < 0.0 or float(vec.max()) > 1.0:
                        raise ValueError(f"Out-of-range percentile rank in {t}/{k}")
                    acc += vec
                    ep[si, 0] = vec[h]
                    ep[si, 1] = vec[u]

                mean_vec = acc / len(valid_list)
                ref_vec = np.asarray(add25[f"{t}/{m}"].ravel(), dtype=np.float64)
                mod_diff = float(np.max(np.abs(mean_vec - ref_vec)))
                assert mod_diff <= 1e-15, f"Module score mismatch vs additional25.npz on {t}/{m}: {mod_diff}"
                max_mod_diffs[m] = mod_diff
                endpoint_arrays.append(ep)

        assert len(set(raw_counts)) == 1
        assert len(set(excl_sp_counts)) == 1
        assert all(order == valid_src_orders[0] for order in valid_src_orders), (
            f"Source storage order differs across methods on {t}"
        )

        pack[f"{t}/sources"] = np.array(valid_src_orders[0], dtype="U")
        pack[f"{t}/ranks"] = np.stack(endpoint_arrays, axis=0)

        check_rows.append(
            {
                "target": t,
                "parent": pm[t],
                "n_modules": n_modules,
                "pairs": m_pairs,
                "raw_edges_per_method": raw_counts[0],
                "excluded_same_parent_per_method": excl_sp_counts[0],
                "valid_edges_per_method": len(valid_src_orders[0]),
                "valid_source_parents": len(expected_src_parents),
                "max_abs_module_diff_pca": max_mod_diffs["HDP_PCA"],
                "max_abs_module_diff_coral": max_mod_diffs["HDP_CORAL"],
                "max_abs_module_diff_ks": max_mod_diffs["HDP_KS_Nam"],
                "max_abs_module_diff_signflip": max_mod_diffs["HDP_Random_SignFlip_LR"],
                "cache_filename": cache_name,
                "cache_sha256": cache_digest,
            }
        )

    for m in METHODS:
        assert total_valid_edges[m] == 2916, f"Expected 2916 valid edges for {m}, got {total_valid_edges[m]}"
        assert total_same_family_excluded[m] == 0

    check_df = pd.DataFrame(check_rows)
    assert len(check_df) == 75
    assert int(check_df["pairs"].sum()) == 15428
    assert int(check_df["valid_edges_per_method"].sum()) == 2916

    if not args.no_verify_bundled:
        bundled_csv = pd.read_csv(ev / "source_ranks38_check.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(check_df, bundled_csv, check_exact=True)
        with np.load(ev / "source_ranks38.npz") as bundled_npz:
            assert set(bundled_npz.files) == set(pack.keys())
            for k, arr in pack.items():
                assert np.array_equal(bundled_npz[k], arr), f"Array mismatch in source_ranks38.npz: {k}"
        print(
            "Verified exact agreement with bundled source_ranks38_check.csv and source_ranks38.npz "
            "(75 targets, 15,428 pairs, 2,916 valid edges x 4 methods)."
        )

    if args.out is not None:
        out_dir = args.out.resolve()
        assert not out_dir.is_relative_to(refits_dir), "Refusing to write inside refits directory"
        out_dir.mkdir(parents=True, exist_ok=True)
        check_df.to_csv(out_dir / "source_ranks38_check.csv", index=False)
        np.savez_compressed(out_dir / "source_ranks38.npz", **pack)
        sz = (out_dir / "source_ranks38.npz").stat().st_size
        print(
            f"Wrote source_ranks38_check.csv (75 rows) and source_ranks38.npz ({sz:,} bytes) -> {out_dir}"
        )


if __name__ == "__main__":
    main()
