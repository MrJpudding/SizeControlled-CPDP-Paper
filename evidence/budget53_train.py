"""Standalone CPU Dev-21 head trainer for v53 shared-visible-prefix diagnostic.

Matches the v51 primary 5-seed GELU recipe (seeds 42--46, PCA-32 random_state=42,
Linear and ResidualHead GELU MLP, Base and RP using FULL-FILE log SLOC, all
preprocessing and training fitted strictly on Dev-21 200 pairs, frozen before
evaluating Holdout-1 and Holdout-2, zero early stopping or tuning).

Reads local shared-budget .npz embeddings strictly from --local-work-dir (outside
source/), verifies exact 880-file shared-prefix SHA-256 identity between Jina and
Qwen, and exports strictly anonymized external pair scores (budget53_pairs.csv)
and metadata (budget53_meta.json) into source/evidence/.
"""
from __future__ import annotations

import argparse
import hashlib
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

from budget53_budget import MODEL_REVS, PANEL_SPECS, digest_list, read_corpora, sha256_file

MODELS = [
    ("jina_code_v2", "jinaai/jina-embeddings-v2-base-code", 1536, MODEL_REVS["jina_code_v2"]),
    ("qwen25_coder_1_5b", "Qwen/Qwen2.5-Coder-1.5B", 3072, MODEL_REVS["qwen25_coder_1_5b"]),
]
CONDITIONS = [
    ("base", False, False),
    ("rp", True, True),
]
SEEDS = [42, 43, 44, 45, 46]
PENALTY_WEIGHT = 0.5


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


def load_shared_embeddings(
    model_key: str,
    expected_dim: int,
    expected_rev: str,
    texts: dict[str, dict[str, str]],
    shared_local: dict[str, object],
    local_work_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]], list[str]]:
    rec_by_cohort: dict[str, list[dict[str, object]]] = {"dev21": [], "holdout1": [], "holdout2": []}
    for r in shared_local["records"]:
        rec_by_cohort[r["cohort_key"]].append(r)

    tok_key = "shared_tokens_jina" if model_key == "jina_code_v2" else "shared_tokens_qwen"
    embeddings: dict[str, np.ndarray] = {}
    provenance: dict[str, dict[str, object]] = {}
    prefix_shas_all: list[str] = []

    for cohort_key in ("dev21", "holdout1", "holdout2"):
        recs = rec_by_cohort[cohort_key]
        npz_path = local_work_dir / "embeddings" / f"{model_key}_{cohort_key}.npz"
        npz_sha = sha256_file(npz_path)
        with np.load(npz_path, allow_pickle=False) as data:
            fids = data["file_ids"].tolist()
            expected_ids = [r["file_id"] for r in recs]
            assert fids == expected_ids == list(texts[cohort_key]), (model_key, cohort_key)
            assert data["source_sha256"].tolist() == [r["orig_sha256"] for r in recs], (model_key, cohort_key)
            p_shas = data["prefix_sha256"].tolist()
            assert p_shas == [r["prefix_sha256"] for r in recs], (model_key, cohort_key)
            assert data["shared_chars"].tolist() == [int(r["shared_chars"]) for r in recs], (model_key, cohort_key)
            t_cnts = data["token_counts"].tolist()
            assert t_cnts == [int(r[tok_key]) for r in recs], (model_key, cohort_key)
            assert all(0 < t <= 1024 for t in t_cnts), (model_key, cohort_key)
            mat = data["embedding"]
            assert mat.shape == (len(expected_ids), expected_dim) and np.isfinite(mat).all()
            md = json.loads(str(data["metadata"]))
            assert md["model_key"] == model_key and md["revision"] == expected_rev
            assert md["truncation_during_encoding"] is False
            embeddings[cohort_key] = mat.astype(np.float64)
            prefix_shas_all.extend(p_shas)
            provenance[cohort_key] = {
                "npz_sha256": npz_sha,
                "shape": list(mat.shape),
                "stored_dtype": str(mat.dtype),
                "files": int(md["files"]),
                "min_shared_tokens": int(md["min_shared_tokens"]),
                "max_shared_tokens": int(md["max_shared_tokens"]),
                "peak_allocated_gib": float(md["peak_allocated_gib"]),
                "peak_reserved_gib": float(md["peak_reserved_gib"]),
                "encoding_seconds": float(md["encoding_seconds"]),
                "ordered_prefix_sha256_digest": str(md["ordered_prefix_sha256_digest"]),
                "truncation_during_encoding": False,
                "revision": str(md["revision"]),
            }
    return embeddings, provenance, prefix_shas_all


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdp-dir", type=Path, required=True)
    parser.add_argument("--local-work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    proto_path = out_dir / "budget53_protocol.txt"
    bmeta_path = out_dir / "budget53_budget_meta.json"
    smoke_path = out_dir / "budget53_smoke_summary.json"
    files_csv_path = out_dir / "budget53_files.csv"
    a51_pairs_path = out_dir / "ablation51_pairs.csv"
    local_shared_path = args.local_work_dir / "shared_prefixes_local.json"

    for p in (proto_path, bmeta_path, smoke_path, files_csv_path, a51_pairs_path, local_shared_path):
        assert p.is_file(), f"Missing required input: {p}"

    shared_local = json.loads(local_shared_path.read_text(encoding="utf-8"))
    bmeta = json.loads(bmeta_path.read_text(encoding="utf-8"))
    smoke_meta = json.loads(smoke_path.read_text(encoding="utf-8"))
    assert all(smoke_meta["models"][m[0]]["passed_gate"] is True for m in MODELS)

    fit_warnings: list[str] = []
    fit_failures: list[str] = []

    with threadpool_limits(limits=1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            panels, texts = read_corpora(args.hdp_dir)
            # Explicitly FULL-FILE log(SLOC) for RP residualization and score penalty
            length = {
                k: np.log(np.concatenate([v["sloc_buggy"].to_numpy(), v["sloc_clean"].to_numpy()]).astype(np.float64))
                for k, v in panels.items()
            }

            ext_rows: list[dict[str, object]] = []
            dev_rows: list[dict[str, object]] = []
            model_prov: dict[str, object] = {}
            prefix_shas_by_model: dict[str, list[str]] = {}

            for model_key, checkpoint, dim, rev in MODELS:
                print(f"[train] Processing {model_key}...", flush=True)
                emb, prov, p_shas = load_shared_embeddings(model_key, dim, rev, texts, shared_local, args.local_work_dir)
                prefix_shas_by_model[model_key] = p_shas
                enc_sum = json.loads((args.local_work_dir / f"encode_summary_{model_key}.json").read_text(encoding="utf-8"))
                model_prov[model_key] = {
                    "checkpoint": checkpoint,
                    "dimension": dim,
                    "revision": rev,
                    "encode_environment": enc_sum["environment"],
                    "ordered_shared_prefix_sha256_digest": digest_list(p_shas),
                    "cohorts": prov,
                }

                scores_all: dict[str, dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]] = {
                    "dev21": {},
                    "holdout1": {},
                    "holdout2": {},
                }
                for cond_name, r_flag, p_flag in CONDITIONS:
                    z = preprocess_features(emb, length, residual=r_flag)
                    for head in ("linear", "mlp"):
                        sc_dict = fit_primary_head(z, length["dev21"], head=head, penalty=p_flag)
                        for panel_name in ("dev21", "holdout1", "holdout2"):
                            scores_all[panel_name][(head, cond_name)] = (sc_dict[panel_name][0], sc_dict[panel_name][1])

                # Export external H1+H2 anonymized rows (bundled) and Dev-21 rows (local audit only)
                for cohort_key, cohort_tag, target_list in [
                    ("dev21", "dev21", dev_rows),
                    ("holdout1", "H1", ext_rows),
                    ("holdout2", "H2", ext_rows),
                ]:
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
                                sb_v = float(sb_arr[idx])
                                sc_v = float(sc_arr[idx])
                                w_v = float(pair_win(np.array([sb_v]), np.array([sc_v]))[0])
                                rec[f"{cond_name}_sb"] = sb_v
                                rec[f"{cond_name}_sc"] = sc_v
                                rec[f"{cond_name}_win"] = w_v
                            target_list.append(rec)

            assert prefix_shas_by_model["jina_code_v2"] == prefix_shas_by_model["qwen25_coder_1_5b"]
            assert digest_list(prefix_shas_by_model["jina_code_v2"]) == bmeta["verification"]["ordered_shared_prefix_sha256_digest_jina"]

            for w in caught:
                fit_warnings.append(f"{w.category.__name__}: {w.message}")

    ext_df = pd.DataFrame(ext_rows)
    dev_df = pd.DataFrame(dev_rows)
    assert len(ext_df) == 240 * 2 * 2, len(ext_df)
    assert len(dev_df) == 200 * 2 * 2, len(dev_df)
    assert np.isfinite(ext_df.select_dtypes("number")).all().all()
    assert np.isfinite(dev_df.select_dtypes("number")).all().all()

    pairs_out = out_dir / "budget53_pairs.csv"
    ext_df.to_csv(pairs_out, index=False)
    dev_out = args.local_work_dir / "dev21_scores.csv"
    dev_df.to_csv(dev_out, index=False)

    meta = {
        "protocol": "v53_posthoc_shared_visible_prefix_diagnostic",
        "protocol_file": "budget53_protocol.txt",
        "protocol_sha256": sha256_file(proto_path),
        "budget_meta_sha256": sha256_file(bmeta_path),
        "smoke_summary_sha256": sha256_file(smoke_path),
        "budget53_files_csv_sha256": sha256_file(files_csv_path),
        "bundled_v51_ablation_pairs_sha256": sha256_file(a51_pairs_path),
        "scope_disclaimer": (
            "Post-hoc shared-visible-source-text-budget sensitivity diagnostic on Jina-Code-v2 and Qwen2.5-Coder-1.5B "
            "using already-inspected external cohorts (Holdout-1 and Holdout-2). Guarantees verbatim identical Unicode "
            "code-point prefix per file (<=4096 chars, <=1024 tokens in both tokenizers, zero post-slice truncation) "
            "rather than identical token representations or equal compute. Not a fresh holdout, not full context; "
            "RP uses full-file log(SLOC); both encoder input prefixes and Dev-21 head training change jointly versus v51, "
            "so no isolated causal truncation effect is identified."
        ),
        "training_environment": {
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
            "rp_length_target": "full_file_log_sloc",
            "linear": {"epochs": 100, "lr": 0.005, "weight_decay": 0.05},
            "mlp": {"arch": "ResidualHead(LN32-L32-GELU-Drop0.4-L32 + skip -> L1)", "epochs": 80, "lr": 0.003, "weight_decay": 0.02},
            "model_order": [m[0] for m in MODELS],
            "condition_order": [c[0] for c in CONDITIONS],
        },
        "train_test_isolation": {
            "dev21_pairs": 200,
            "dev21_repos": 21,
            "holdout1_pairs": 80,
            "holdout1_repos": 8,
            "holdout2_pairs": 160,
            "holdout2_repos": 16,
            "all_880_input_prefix_hashes_equal_between_backbones": True,
            "ordered_shared_prefix_sha256_digest": digest_list(prefix_shas_by_model["jina_code_v2"]),
            "all_preprocessing_and_training_fit_on_dev21_only": True,
            "no_early_stopping_or_tuning": True,
        },
        "models": model_prov,
        "fit_stats": {
            "n_fit_warnings": len(fit_warnings),
            "fit_warnings": fit_warnings,
            "n_fit_failures": len(fit_failures),
            "fit_failures": fit_failures,
        },
        "outputs": {
            "budget53_pairs_csv_sha256": sha256_file(pairs_out),
            "budget53_pairs_rows": int(len(ext_df)),
        },
    }
    meta_out = out_dir / "budget53_meta.json"
    meta_out.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[train] Saved {pairs_out.name} ({len(ext_df)} rows) and {meta_out.name}; "
        f"warnings={len(fit_warnings)}, failures={len(fit_failures)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
