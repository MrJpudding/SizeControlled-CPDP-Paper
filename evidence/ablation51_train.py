"""Standalone CPU trainer for v51 post-hoc 2x2 (R x P) ablation on frozen Phase-2 caches.

Strictly read-only over external frozen embedding caches and pair/source tables.
Zero hardcoded local paths, zero network calls, zero GPU/backbone execution, and
zero modification of any external or archived files.

Usage (with the CUDA/PyTorch/sklearn Python environment on local CPU):
    python -X utf8 -B ablation51_train.py \
        --p2-dir <path-to-OrthoDistill_HDP_Phase2> \
        --hdp-dir <path-to-OrthoDistill-HDP> \
        --out-dir .
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

MODELS = [
    ("codet5p_110m_emb", "Salesforce/codet5p-110m-embedding", 512, 256, "d9f3a534af4252f04b10cd9f78e05037542d10f6"),
    ("qwen25_coder_1_5b", "Qwen/Qwen2.5-Coder-1.5B", 2048, 3072, "df3ce67c0e24480f20468b6ef2894622d69eb73b"),
    ("jina_code_v2", "jinaai/jina-embeddings-v2-base-code", 4096, 1536, "516f4baf13dec4ddddda8631e019b5737c8bc250"),
    ("qwen25_coder_3b", "Qwen/Qwen2.5-Coder-3B", 2048, 4096, "09d9bc5d376b0cfa0100a0694ea7de7232525803"),
    ("starcoder2_3b", "bigcode/starcoder2-3b", 2048, 6144, "733247c55e3f73af49ce8e9c7949bf14af205928"),
]

PANEL_SPECS = {
    "dev21": ("01_sealed_legacy_and_core/modern_sod_bench/outputs/modern_sod_bench", 200, 21),
    "holdout1": ("01_sealed_legacy_and_core/reconstruct_p2/p2a_holdout", 80, 8),
    "holdout2": ("03_p5_remediation/step2_holdout2/holdout2", 160, 16),
}

CONDITIONS = [
    ("base", False, False),
    ("r_only", True, False),
    ("p_only", False, True),
    ("rp", True, True),
]

SEEDS = [42, 43, 44, 45, 46]
PENALTY_WEIGHT = 0.5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pair_win(sb: np.ndarray, sc: np.ndarray) -> np.ndarray:
    diff = np.asarray(sb, dtype=np.float64) - np.asarray(sc, dtype=np.float64)
    return np.where(diff > 1e-12, 1.0, np.where(diff < -1e-12, 0.0, 0.5))


class ResidualHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(32),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(32, 32),
        )
        self.output = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(x + self.branch(x)).squeeze(-1)


def read_corpora(hdp_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    panels: dict[str, pd.DataFrame] = {}
    texts: dict[str, dict[str, str]] = {}
    hashes: dict[str, dict[str, str]] = {}
    for key, (rel_prefix, n_expected, repos_expected) in PANEL_SPECS.items():
        prefix = hdp_dir / rel_prefix
        pairs_path = prefix.with_name(prefix.name + "_pairs.csv")
        src_path = prefix.with_name(prefix.name + "_sources.jsonl")
        hashes[key] = {
            "pairs_csv_sha256": sha256_file(pairs_path),
            "sources_jsonl_sha256": sha256_file(src_path),
        }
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


def load_model_embeddings(
    model_key: str,
    expected_dim: int,
    expected_max_len: int,
    expected_rev: str,
    corpora: dict[str, dict[str, str]],
    p2_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]]]:
    embeddings: dict[str, np.ndarray] = {}
    provenance: dict[str, dict[str, object]] = {}
    for corpus, text_map in corpora.items():
        npz_path = p2_dir / "embeddings" / f"{model_key}_{corpus}.npz"
        npz_sha = sha256_file(npz_path)
        with np.load(npz_path, allow_pickle=False) as data:
            identifiers = data["file_ids"].tolist()
            expected_ids = list(text_map)
            assert identifiers == expected_ids, (model_key, corpus, "file_ids order mismatch")
            expected_sha = [hashlib.sha256(text_map[fid].encode("utf-8")).hexdigest() for fid in identifiers]
            assert data["source_sha256"].tolist() == expected_sha, (model_key, corpus, "source_sha256 mismatch")
            matrix = data["embedding"]
            assert matrix.shape == (len(expected_ids), expected_dim), (model_key, corpus, matrix.shape)
            assert np.isfinite(matrix).all(), (model_key, corpus, "non-finite embedding")
            embeddings[corpus] = matrix.astype(np.float64)
            meta = json.loads(str(data["metadata"]))
            assert meta["model_key"] == model_key, (model_key, corpus, meta["model_key"])
            assert meta["revision"] == expected_rev, (model_key, corpus, meta["revision"])
            assert int(meta["max_length"]) == expected_max_len, (model_key, corpus, meta["max_length"])
            assert int(meta["dimension"]) == expected_dim, (model_key, corpus, meta["dimension"])
            provenance[corpus] = {
                "npz_sha256": npz_sha,
                "shape": list(matrix.shape),
                "stored_dtype": str(matrix.dtype),
                "files": int(meta["files"]),
                "truncated": int(meta["truncated"]),
                "max_input_tokens": int(meta["max_input_tokens"]),
                "pooling": str(meta["pooling"]),
                "precision": str(meta["precision"]),
                "revision": str(meta["revision"]),
            }
    return embeddings, provenance


def preprocess_features(
    emb: dict[str, np.ndarray],
    length: dict[str, np.ndarray],
    residual: bool,
) -> dict[str, np.ndarray]:
    development = length["dev21"]
    if residual:
        dev_mean_x = emb["dev21"].mean(axis=0)
        dev_mean_y = development.mean()
        dx = emb["dev21"] - dev_mean_x
        dy = development - dev_mean_y
        slope = (dy @ dx) / (dy @ dy + 1.0)
        x = {
            key: matrix - dev_mean_x - (length[key] - dev_mean_y)[:, None] * slope
            for key, matrix in emb.items()
        }
    else:
        x = emb
    x32 = {key: matrix.astype(np.float32) for key, matrix in x.items()}
    scaler = StandardScaler().fit(x32["dev21"])
    standardized = {key: scaler.transform(matrix) for key, matrix in x32.items()}
    pca = PCA(n_components=32, random_state=42).fit(standardized["dev21"])
    return {key: pca.transform(matrix) for key, matrix in standardized.items()}


def fit_primary_head(
    features: dict[str, np.ndarray],
    dev_length: np.ndarray,
    head: str,
    penalty: bool,
) -> dict[str, np.ndarray]:
    epochs, rate, decay = (100, 0.005, 0.05) if head == "linear" else (80, 0.003, 0.02)
    parts = {k: torch.from_numpy(x).float().chunk(2) for k, x in features.items()}
    buggy, clean = parts["dev21"]
    size = torch.from_numpy(dev_length).float()
    size = (size - size.mean()) / (size.std() + 1e-8)
    scores = {panel: np.zeros((2, len(pair[0])), dtype=np.float64) for panel, pair in parts.items()}

    for seed in SEEDS:
        torch.manual_seed(seed)
        model: nn.Module = nn.Linear(32, 1) if head == "linear" else ResidualHead()
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
        for _ in range(epochs):
            optimizer.zero_grad()
            sb = model(buggy).squeeze(-1)
            sc = model(clean).squeeze(-1)
            loss = nn.functional.softplus(sc - sb).mean()
            if penalty:
                current = torch.cat([sb, sc])
                current = (current - current.mean()) / (current.std() + 1e-8)
                loss = loss + PENALTY_WEIGHT * (current * size).mean().square()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            for panel, (xb, xc) in parts.items():
                for side, x in enumerate((xb, xc)):
                    out = model(x).squeeze(-1).numpy()
                    assert np.isfinite(out).all(), (head, penalty, seed, panel, side)
                    scores[panel][side] += out / len(SEEDS)
    return scores


def compare_against_archived(
    archived_path: Path,
    panel_frame: pd.DataFrame,
    scores_by_head_cond: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict[str, object]]:
    ref = pd.read_csv(archived_path, float_precision="round_trip").set_index("pair_id")
    assert list(ref.index) == list(panel_frame.index), archived_path.name
    assert (ref["repo"] == panel_frame["repo"]).all(), archived_path.name
    assert (ref["sloc_buggy"] == panel_frame["sloc_buggy"]).all(), archived_path.name
    assert (ref["sloc_clean"] == panel_frame["sloc_clean"]).all(), archived_path.name
    out: dict[str, dict[str, object]] = {}
    for head in ("linear", "mlp"):
        for cond in ("base", "rp"):
            sb, sc = scores_by_head_cond[(head, cond)]
            win = pair_win(sb, sc)
            prefix = f"primary_{head}_{cond}"
            ref_sb = ref[f"{prefix}_sb"].to_numpy(dtype=np.float64)
            ref_sc = ref[f"{prefix}_sc"].to_numpy(dtype=np.float64)
            ref_win = ref[prefix].to_numpy(dtype=np.float64)
            max_sb = float(np.max(np.abs(sb - ref_sb)))
            max_sc = float(np.max(np.abs(sc - ref_sc)))
            max_err = max(max_sb, max_sc)
            mism_idx = np.where(win != ref_win)[0]
            out[f"{head}_{cond}"] = {
                "max_abs_sb_diff": max_sb,
                "max_abs_sc_diff": max_sc,
                "max_abs_score_diff": max_err,
                "n_win_mismatches": int(len(mism_idx)),
                "mismatch_pair_ids": [str(panel_frame.index[i]) for i in mism_idx],
                "rerun_win_rate": float(win.mean()),
                "archived_win_rate": float(ref_win.mean()),
                "win_rate_diff": float(win.mean() - ref_win.mean()),
            }
    return out


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p2-dir", type=Path, required=True, help="Read-only Phase-2 directory containing embeddings/ and per_model/.")
    parser.add_argument("--hdp-dir", type=Path, required=True, help="Read-only OrthoDistill-HDP directory containing the three pairs.csv and sources.jsonl files.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory (defaults to source/evidence/).")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    protocol_path = out_dir / "ablation51_protocol.txt"
    assert protocol_path.is_file(), f"Missing fixed protocol file: {protocol_path}"

    fit_warnings: list[str] = []
    fit_failures: list[str] = []

    with threadpool_limits(limits=1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            panels, texts, panel_hashes = read_corpora(args.hdp_dir)
            length = {
                k: np.log(np.concatenate([v["sloc_buggy"].to_numpy(), v["sloc_clean"].to_numpy()]).astype(np.float64))
                for k, v in panels.items()
            }

            pair_rows: list[dict[str, object]] = []
            model_provenance: dict[str, object] = {}
            dev21_replay: dict[str, object] = {}
            external_replay_bundled: dict[str, object] = {}

            for model_key, checkpoint, max_len, dim, rev in MODELS:
                print(f"Processing {model_key}...", flush=True)
                emb, prov = load_model_embeddings(model_key, dim, max_len, rev, texts, args.p2_dir)
                model_provenance[model_key] = {
                    "checkpoint": checkpoint,
                    "max_length": max_len,
                    "dimension": dim,
                    "revision": rev,
                    "cohorts": prov,
                }

                # Compute PCA(32) basis once per R switch (strictly identical for Base/P_only and R_only/RP)
                z_by_r = {
                    False: preprocess_features(emb, length, residual=False),
                    True: preprocess_features(emb, length, residual=True),
                }

                # Train all 4 conditions x 2 heads strictly on dev21
                scores_all: dict[str, dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]] = {
                    "dev21": {},
                    "holdout1": {},
                    "holdout2": {},
                }
                for cond_name, r_flag, p_flag in CONDITIONS:
                    z = z_by_r[r_flag]
                    for head in ("linear", "mlp"):
                        sc_dict = fit_primary_head(z, length["dev21"], head=head, penalty=p_flag)
                        for panel_name in ("dev21", "holdout1", "holdout2"):
                            sb, sc = sc_dict[panel_name][0], sc_dict[panel_name][1]
                            scores_all[panel_name][(head, cond_name)] = (sb, sc)

                # Replay comparison against archived Phase-2 CSVs (dev21 in P2/per_model, H1/H2 in bundled inputs/phase2)
                dev21_ref_path = args.p2_dir / "per_model" / f"pair_scores_dev21_{model_key}.csv"
                if dev21_ref_path.is_file():
                    dev21_replay[model_key] = compare_against_archived(dev21_ref_path, panels["dev21"], scores_all["dev21"])

                external_replay_bundled[model_key] = {}
                for cohort_key, cohort_tag in (("holdout1", "H1"), ("holdout2", "H2")):
                    bundled_ref = out_dir / "inputs" / "phase2" / f"pair_scores_{cohort_key}_{model_key}.csv"
                    assert bundled_ref.is_file(), f"Missing bundled Phase-2 file: {bundled_ref}"
                    external_replay_bundled[model_key][cohort_tag] = compare_against_archived(
                        bundled_ref, panels[cohort_key], scores_all[cohort_key]
                    )

                # Append anonymized external pair-level rows (H1 + H2)
                for cohort_key, cohort_tag in (("holdout1", "H1"), ("holdout2", "H2")):
                    frame = panels[cohort_key]
                    for head in ("linear", "mlp"):
                        for idx, (pid, row) in enumerate(frame.iterrows()):
                            rec: dict[str, object] = {
                                "cohort": cohort_tag,
                                "pair_id": str(pid),
                                "repo": str(row["repo"]),
                                "language": str(row["language"]),
                                "sloc_buggy": int(row["sloc_buggy"]),
                                "sloc_clean": int(row["sloc_clean"]),
                                "buggy_is_shorter": int(bool(row["buggy_is_shorter"])),
                                "model": model_key,
                                "head": head,
                            }
                            for cond_name, _, _ in CONDITIONS:
                                sb_arr, sc_arr = scores_all[cohort_key][(head, cond_name)]
                                sb_val = float(sb_arr[idx])
                                sc_val = float(sc_arr[idx])
                                w_val = float(pair_win(np.array([sb_val]), np.array([sc_val]))[0])
                                rec[f"{cond_name}_sb"] = sb_val
                                rec[f"{cond_name}_sc"] = sc_val
                                rec[f"{cond_name}_win"] = w_val
                            pair_rows.append(rec)

            for w in caught:
                fit_warnings.append(f"{w.category.__name__}: {w.message}")

    pairs_df = pd.DataFrame(pair_rows)
    assert len(pairs_df) == 240 * len(MODELS) * 2, len(pairs_df)
    assert np.isfinite(pairs_df.select_dtypes("number")).all().all(), "Non-finite output values"

    pairs_out = out_dir / "ablation51_pairs.csv"
    pairs_df.to_csv(pairs_out, index=False)

    bundled_phase2_hashes = {
        f"inputs/phase2/pair_scores_{cohort}_{m[0]}.csv": sha256_file(
            out_dir / "inputs" / "phase2" / f"pair_scores_{cohort}_{m[0]}.csv"
        )
        for cohort in ("holdout1", "holdout2")
        for m in MODELS
    }

    max_ext_err = 0.0
    total_ext_mism = 0
    for m_key in external_replay_bundled:
        for cohort_tag in ("H1", "H2"):
            for cell_stats in external_replay_bundled[m_key][cohort_tag].values():
                max_ext_err = max(max_ext_err, float(cell_stats["max_abs_score_diff"]))
                total_ext_mism += int(cell_stats["n_win_mismatches"])

    meta = {
        "protocol": "v51_posthoc_2x2_residualization_penalty_ablation",
        "protocol_file": "ablation51_protocol.txt",
        "protocol_sha256": sha256_file(protocol_path),
        "scope_disclaimer": (
            "Post-hoc 2x2 factorial ablation decoupling Dev-21 ridge residualization (R) and score-length "
            "correlation penalty (P, lambda=0.5) on existing complete single-prefix frozen Phase-2 embedding caches. "
            "Holdout-1 and Holdout-2 were previously inspected; not a fresh confirmatory validation, not a matched-budget "
            "or truncation-removal experiment, and supports no causal or truncation attribution."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "threadpool_limits": 1,
            "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM", ""),
        },
        "hyperparameters": {
            "protocol_recipe": "primary_5seed_gelu",
            "seeds": SEEDS,
            "pca_components": 32,
            "pca_random_state": 42,
            "ridge_alpha": 1.0,
            "penalty_weight": PENALTY_WEIGHT,
            "linear": {"epochs": 100, "lr": 0.005, "weight_decay": 0.05},
            "mlp": {"arch": "ResidualHead(LN32-L32-GELU-Drop0.4-L32 + skip -> L1)", "epochs": 80, "lr": 0.003, "weight_decay": 0.02},
            "model_order": [m[0] for m in MODELS],
            "condition_order": [c[0] for c in CONDITIONS],
        },
        "external_panel_hashes": panel_hashes,
        "bundled_phase2_hashes": bundled_phase2_hashes,
        "models": model_provenance,
        "train_test_isolation": {
            "dev21_pairs": 200,
            "dev21_repos": 21,
            "holdout1_pairs": 80,
            "holdout1_repos": 8,
            "holdout2_pairs": 160,
            "holdout2_repos": 16,
            "disjoint_repos_verified": True,
            "disjoint_pair_ids_verified": True,
            "file_ids_and_source_sha256_verified": True,
            "all_preprocessing_and_training_fit_on_dev21_only": True,
        },
        "fit_stats": {
            "n_fit_warnings": len(fit_warnings),
            "fit_warnings": fit_warnings,
            "n_fit_failures": len(fit_failures),
            "fit_failures": fit_failures,
        },
        "replay_summary": {
            "external_max_abs_score_diff": max_ext_err,
            "external_total_win_mismatches": total_ext_mism,
            "exact_external_replay_within_1e5_zero_mismatch": bool(max_ext_err <= 1e-5 and total_ext_mism == 0),
            "dev21_replay": dev21_replay,
            "external_replay": external_replay_bundled,
        },
        "outputs": {
            "ablation51_pairs_csv_sha256": sha256_file(pairs_out),
            "ablation51_pairs_rows": int(len(pairs_df)),
        },
    }

    meta_out = out_dir / "ablation51_meta.json"
    meta_out.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Saved {pairs_out.name} ({len(pairs_df)} rows) and {meta_out.name}. "
        f"External replay: max_abs_err={max_ext_err:.4e}, win_mismatches={total_ext_mism}, warnings={len(fit_warnings)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
