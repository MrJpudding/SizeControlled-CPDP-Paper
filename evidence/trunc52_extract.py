"""Parameterized standalone CPU extractor for v52 pairwise truncation stratification.

Strictly read-only over external frozen Phase-2 embedding caches and locked
raw pair/source tables. Does NOT run old Phase-2 main programs, does NOT import
torch or scikit-learn, does NOT perform re-encoding, and writes ONLY anonymized
pair-level token-count/truncation indicators and SHA-256 verification metadata
(zero source code, zero embeddings, zero file paths, zero commit SHAs, zero
author identities, zero model weights, and zero local machine paths).

Usage (from source/evidence/):
    python -X utf8 -B trunc52_extract.py \
        --p2-dir <path-to-OrthoDistill_HDP_Phase2> \
        --hdp-dir <path-to-OrthoDistill-HDP> \
        --out-dir .
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = [
    ("codet5p_110m_emb", "Salesforce/codet5p-110m-embedding", 512, 256, "d9f3a534af4252f04b10cd9f78e05037542d10f6", 319),
    ("qwen25_coder_1_5b", "Qwen/Qwen2.5-Coder-1.5B", 2048, 3072, "df3ce67c0e24480f20468b6ef2894622d69eb73b", 219),
    ("jina_code_v2", "jinaai/jina-embeddings-v2-base-code", 4096, 1536, "516f4baf13dec4ddddda8631e019b5737c8bc250", 133),
    ("qwen25_coder_3b", "Qwen/Qwen2.5-Coder-3B", 2048, 4096, "09d9bc5d376b0cfa0100a0694ea7de7232525803", 219),
    ("starcoder2_3b", "bigcode/starcoder2-3b", 2048, 6144, "733247c55e3f73af49ce8e9c7949bf14af205928", 229),
]

PANEL_SPECS = {
    "dev21": ("dev21", "01_sealed_legacy_and_core/modern_sod_bench/outputs/modern_sod_bench", 200, 21),
    "holdout1": ("H1", "01_sealed_legacy_and_core/reconstruct_p2/p2a_holdout", 80, 8),
    "holdout2": ("H2", "03_p5_remediation/step2_holdout2/holdout2", 160, 16),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_corpora(
    hdp_dir: Path,
    expected_hashes: dict[str, dict[str, str]],
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    panels: dict[str, pd.DataFrame] = {}
    texts: dict[str, dict[str, str]] = {}
    hashes: dict[str, dict[str, str]] = {}
    for key, (_, rel_prefix, n_expected, repos_expected) in PANEL_SPECS.items():
        prefix = hdp_dir / rel_prefix
        pairs_path = prefix.with_name(prefix.name + "_pairs.csv")
        src_path = prefix.with_name(prefix.name + "_sources.jsonl")
        pairs_sha = sha256_file(pairs_path)
        src_sha = sha256_file(src_path)
        assert pairs_sha == expected_hashes[key]["pairs_csv_sha256"], (key, "pairs_csv_sha256 mismatch")
        assert src_sha == expected_hashes[key]["sources_jsonl_sha256"], (key, "sources_jsonl_sha256 mismatch")
        hashes[key] = {"pairs_csv_sha256": pairs_sha, "sources_jsonl_sha256": src_sha}

        frame = pd.read_csv(pairs_path).set_index("pair_id")
        with src_path.open(encoding="utf-8-sig") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        source = {line["pair_id"]: line for line in records}
        assert len(frame) == len(records) == len(source) == n_expected, (key, len(frame), len(records))
        assert set(frame.index) == source.keys() and frame.index.is_unique, key
        assert frame["repo"].nunique() == repos_expected, (key, frame["repo"].nunique())
        if "ts_sloc_buggy" in frame:
            for side in ("buggy", "clean"):
                assert frame[f"ts_sloc_{side}"].equals(frame[f"sloc_{side}"]), (key, side)
        assert (frame[["sloc_buggy", "sloc_clean"]] > 0).all().all(), key
        assert (frame["rel_sloc_diff"] <= 0.1 + 1e-9).all(), key
        shorter = frame["sloc_buggy"] < frame["sloc_clean"]
        assert (frame["size_direction"].isin(["clean_longer", "buggy_shorter"]) == shorter).all(), key
        assert not (frame["sloc_buggy"] == frame["sloc_clean"]).any(), key
        if "buggy_is_shorter" in frame:
            assert (frame["buggy_is_shorter"].astype(int) == shorter).all(), key
        frame["buggy_is_shorter"] = shorter
        if key != "dev21":
            assert (frame.groupby("repo").size() == 10).all(), key
            assert (frame.groupby("repo")["buggy_is_shorter"].sum() == 5).all(), key
        panels[key] = frame

        texts[key] = {}
        for side in ("buggy", "clean"):
            code_key = f"{side}_source" if key == "holdout2" else f"{side}_code_raw"
            for pid, row in frame.iterrows():
                item = source[pid]
                for field in ("repo", "language", "commit_sha", "parent_sha", f"{side}_path"):
                    assert item[field] == row[field], (key, pid, field)
                code = item[code_key]
                assert isinstance(code, str) and code.strip(), (key, pid, code_key)
                texts[key][f"{pid}::{side}"] = code

    for left, right in itertools.combinations(panels.values(), 2):
        assert set(left["repo"]).isdisjoint(right["repo"]), "Repository overlap across panels"
        assert set(left.index).isdisjoint(right.index), "Pair-ID overlap across panels"
    return panels, texts, hashes


def classify_pair(tb: int, tc: int) -> tuple[str, str]:
    if tb == 0 and tc == 0:
        return "neither", "neither"
    if tb == 1 and tc == 0:
        return "touched_only", "single_side"
    if tb == 0 and tc == 1:
        return "control_only", "single_side"
    return "both", "both"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p2-dir", type=Path, required=True, help="Read-only Phase-2 directory containing embeddings/, extract.py, phase2.py, and metadata.")
    parser.add_argument("--hdp-dir", type=Path, required=True, help="Read-only OrthoDistill-HDP directory containing the three pairs.csv and sources.jsonl files.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory (defaults to source/evidence/).")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    proto_path = out_dir / "trunc52_protocol.txt"
    meta51_path = out_dir / "ablation51_meta.json"
    pairs51_path = out_dir / "ablation51_pairs.csv"
    assert proto_path.is_file(), f"Missing protocol: {proto_path}"
    assert meta51_path.is_file(), f"Missing v51 meta: {meta51_path}"
    assert pairs51_path.is_file(), f"Missing v51 pairs: {pairs51_path}"

    meta51 = json.loads(meta51_path.read_text(encoding="utf-8"))
    pairs51 = pd.read_csv(pairs51_path, float_precision="round_trip")
    assert len(pairs51) == 2400, len(pairs51)

    panels, texts, panel_hashes = read_corpora(args.hdp_dir, meta51["external_panel_hashes"])

    # Reference Phase-2 scripts and metadata SHA-256 digests (read-only)
    ref_p2_files = {}
    for rel_name in ("extract.py", "phase2.py", "phase2_modern_encoders_audit.json"):
        rp = args.p2_dir / rel_name
        assert rp.is_file(), f"Missing Phase-2 reference file: {rel_name}"
        ref_p2_files[rel_name] = sha256_file(rp)

    # Cross-check external panels against v51 ablation51_pairs.csv and bundled inputs/phase2/
    p51_base = pairs51[(pairs51["model"] == MODELS[0][0]) & (pairs51["head"] == "linear")].copy()
    for cohort_key, cohort_tag in (("holdout1", "H1"), ("holdout2", "H2")):
        frame = panels[cohort_key]
        sub51 = p51_base[p51_base["cohort"] == cohort_tag].set_index("pair_id").loc[frame.index]
        for col in ("repo", "language", "sloc_buggy", "sloc_clean"):
            assert (sub51[col].to_numpy() == frame[col].to_numpy()).all(), (cohort_key, col, "ablation51 mismatch")
        assert (sub51["buggy_is_shorter"].astype(int).to_numpy() == frame["buggy_is_shorter"].astype(int).to_numpy()).all()

    rows: list[dict[str, object]] = []
    model_prov: dict[str, object] = {}

    for model_key, checkpoint, expected_max_len, expected_dim, expected_rev, expected_h2_trunc in MODELS:
        # Cross-check bundled archived inputs/phase2/ pair tables
        for cohort_key in ("holdout1", "holdout2"):
            arch_path = out_dir / "inputs" / "phase2" / f"pair_scores_{cohort_key}_{model_key}.csv"
            arch_df = pd.read_csv(arch_path, float_precision="round_trip").set_index("pair_id")
            frame = panels[cohort_key]
            assert list(arch_df.index) == list(frame.index), (model_key, cohort_key, "archived index mismatch")
            for col in ("repo", "sloc_buggy", "sloc_clean"):
                assert (arch_df[col].to_numpy() == frame[col].to_numpy()).all(), (model_key, cohort_key, col)

        cohort_prov: dict[str, object] = {}
        for cohort_key, (cohort_tag, _, n_pairs_exp, n_repos_exp) in PANEL_SPECS.items():
            frame = panels[cohort_key]
            text_map = texts[cohort_key]
            npz_path = args.p2_dir / "embeddings" / f"{model_key}_{cohort_key}.npz"
            npz_sha = sha256_file(npz_path)
            assert npz_sha == meta51["models"][model_key]["cohorts"][cohort_key]["npz_sha256"], (model_key, cohort_key, "npz sha mismatch")

            with np.load(npz_path, allow_pickle=False) as data:
                file_ids = [str(x) for x in data["file_ids"].tolist()]
                expected_ids = [f"{pid}::buggy" for pid in frame.index] + [f"{pid}::clean" for pid in frame.index]
                assert file_ids == expected_ids, (model_key, cohort_key, "file_ids alignment mismatch")
                assert file_ids == list(text_map), (model_key, cohort_key, "text_map order mismatch")

                expected_shas = [hashlib.sha256(text_map[fid].encode("utf-8")).hexdigest() for fid in file_ids]
                actual_shas = [str(x) for x in data["source_sha256"].tolist()]
                assert actual_shas == expected_shas, (model_key, cohort_key, "source_sha256 mismatch")

                emb = data["embedding"]
                assert emb.shape == (2 * n_pairs_exp, expected_dim), (model_key, cohort_key, emb.shape)
                assert np.isfinite(emb).all(), (model_key, cohort_key, "non-finite embedding")

                md = json.loads(str(data["metadata"]))
                assert md["model_key"] == model_key, (model_key, cohort_key)
                assert md["revision"] == expected_rev, (model_key, cohort_key)
                assert int(md["max_length"]) == expected_max_len, (model_key, cohort_key)
                assert int(md["dimension"]) == expected_dim, (model_key, cohort_key)
                assert int(md["files"]) == 2 * n_pairs_exp, (model_key, cohort_key)

                tc = np.asarray(data["token_counts"])
                assert tc.shape == (2 * n_pairs_exp,), (model_key, cohort_key, tc.shape)
                assert np.isfinite(tc).all() and np.all(tc > 0), (model_key, cohort_key)
                tc_int = tc.astype(np.int64)
                assert np.array_equal(tc, tc_int), (model_key, cohort_key, "non-integer token_counts")

                n_files_trunc = int(np.sum(tc_int > expected_max_len))
                n_files_eq = int(np.sum(tc_int == expected_max_len))
                assert n_files_trunc == int(md["truncated"]), (model_key, cohort_key, n_files_trunc, md["truncated"])
                assert int(tc_int.max()) == int(md["max_input_tokens"]), (model_key, cohort_key)
                if cohort_key == "holdout2":
                    assert n_files_trunc == expected_h2_trunc, (model_key, n_files_trunc, expected_h2_trunc)

                tc_by_id = dict(zip(file_ids, tc_int.tolist(), strict=True))

                for pid, row in frame.iterrows():
                    tok_b = int(tc_by_id[f"{pid}::buggy"])
                    tok_c = int(tc_by_id[f"{pid}::clean"])
                    tr_b = int(tok_b > expected_max_len)
                    tr_c = int(tok_c > expected_max_len)
                    pat, strat = classify_pair(tr_b, tr_c)
                    rows.append(
                        {
                            "cohort": cohort_tag,
                            "pair_id": str(pid),
                            "repo": str(row["repo"]),
                            "language": str(row["language"]),
                            "sloc_buggy": int(row["sloc_buggy"]),
                            "sloc_clean": int(row["sloc_clean"]),
                            "buggy_is_shorter": int(bool(row["buggy_is_shorter"])),
                            "model": model_key,
                            "max_length": int(expected_max_len),
                            "tokens_buggy": tok_b,
                            "tokens_clean": tok_c,
                            "trunc_buggy": tr_b,
                            "trunc_clean": tr_c,
                            "trunc_pattern": pat,
                            "trunc_stratum": strat,
                        }
                    )

                cohort_prov[cohort_key] = {
                    "cohort_tag": cohort_tag,
                    "npz_sha256": npz_sha,
                    "n_pairs": n_pairs_exp,
                    "n_repos": n_repos_exp,
                    "n_files": 2 * n_pairs_exp,
                    "max_length": expected_max_len,
                    "n_files_truncated_strict_gt": n_files_trunc,
                    "n_files_equal_max_length": n_files_eq,
                    "metadata_truncated_matches_strict_gt": True,
                    "min_input_tokens": int(tc_int.min()),
                    "max_input_tokens": int(tc_int.max()),
                    "pooling": str(md["pooling"]),
                    "precision": str(md["precision"]),
                    "revision": str(md["revision"]),
                }

        model_prov[model_key] = {
            "checkpoint": checkpoint,
            "max_length": expected_max_len,
            "dimension": expected_dim,
            "revision": expected_rev,
            "published_h2_truncated_files": expected_h2_trunc,
            "published_h2_denominator_files": 320,
            "cohorts": cohort_prov,
        }

    out_df = pd.DataFrame(rows)
    assert len(out_df) == (200 + 80 + 160) * len(MODELS), len(out_df)
    pairs_out = out_dir / "trunc52_pairs.csv"
    out_df.to_csv(pairs_out, index=False)

    meta = {
        "protocol": "v52_posthoc_pairwise_truncation_stratification",
        "protocol_file": "trunc52_protocol.txt",
        "protocol_sha256": sha256_file(proto_path),
        "truncation_definition": "strict_gt_max_length (token_count > metadata.max_length; equality not counted as truncated)",
        "scope_disclaimer": (
            "Post-hoc pairwise truncation stratification of the five existing frozen single-prefix Phase-2 caches "
            "evaluated on the locked v51 common-rerun pair scores. Holdout-1 and Holdout-2 were previously inspected; "
            "strata co-vary with difficulty, direction, language, repository composition, and SLOC range; supports no "
            "truncation attribution, matched-budget claim, independent validation, or full-context causal inference."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu_only_no_reencoding",
        },
        "external_panel_hashes": panel_hashes,
        "phase2_reference_file_hashes": ref_p2_files,
        "bundled_input_hashes": {
            "ablation51_pairs.csv": sha256_file(pairs51_path),
            "ablation51_meta.json": sha256_file(meta51_path),
        },
        "alignment_checks": {
            "all_15_npz_sha256_matched_v51_meta": True,
            "all_6_external_panel_sha256_matched_v51_meta": True,
            "all_file_ids_strictly_aligned_by_pair_id_and_side": True,
            "all_source_sha256_verified": True,
            "all_metadata_truncated_matched_strict_gt": True,
            "all_published_h2_file_denominators_matched": True,
            "external_pairs_matched_ablation51_and_archived_phase2": True,
            "total_boundary_equal_max_length_files": 0,
        },
        "models": model_prov,
        "outputs": {
            "trunc52_pairs_csv_sha256": sha256_file(pairs_out),
            "trunc52_pairs_rows": int(len(out_df)),
        },
    }

    meta_out = out_dir / "trunc52_meta.json"
    meta_out.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {pairs_out.name} ({len(out_df)} rows) and {meta_out.name} (all alignment/hash checks PASS).")


if __name__ == "__main__":
    main()
