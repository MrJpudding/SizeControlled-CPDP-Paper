"""Parameterized offline GPU FP16 frozen encoder for v53 shared-visible-prefix budget.

Runs sequentially per model in separate processes (Jina with Phase-2 isolated
runtime PYTHONPATH; Qwen with main runtime). Enforces:
  - HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, local_files_only=True
  - FP16 weights ONLY (explicitly forbids BF16)
  - model.eval(), torch.no_grad(), batch_size=1
  - truncation=False (forbidding any post-slice truncation; asserts exact
    input_ids length <= 1024 and exact UTF-8 SHA-256 match to shared prefix)
  - Exact Phase-2 masked mean/max pooling in FP32
  - Qwen KV cache disabled (model.config.use_cache = False & use_cache=False)
  - Mandatory 8-pair Dev-21 smoke test (<= 6.2 GB peak VRAM, 16/16 finite,
    zero OOM/NaN) gating full encoding
  - Resumable chunked checkpoints and .npz embeddings saved strictly OUTSIDE
    the distribution package.

Zero hardcoded machine paths, zero network calls, zero source text or vectors
written into source/evidence/.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from budget53_budget import (
    CHAR_CAP,
    JINA_CODE_REV,
    MODEL_REVS,
    PANEL_SPECS,
    TOKEN_CAP,
    digest_list,
    read_corpora,
    sha256_file,
    sha256_text,
)

MODEL_DIMS = {
    "jina_code_v2": 1536,
    "qwen25_coder_1_5b": 3072,
}


def load_model_and_tokenizer(model_key: str, model_dir: Path, hf_home: Path | None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if hf_home is not None:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
        os.environ["HF_MODULES_CACHE"] = str(hf_home / "modules")

    assert torch.cuda.is_available(), "CUDA GPU is required for frozen encoding"
    from transformers import AutoModel, AutoTokenizer, __version__ as tf_ver
    import tokenizers

    opts: dict[str, object] = {"local_files_only": True}
    if model_key == "jina_code_v2":
        opts["trust_remote_code"] = True
        opts["code_revision"] = JINA_CODE_REV

    tok = AutoTokenizer.from_pretrained(model_dir, **opts)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.pad_token is not None

    dtype_key = "torch_dtype" if tf_ver.startswith("4.") else "dtype"
    model = AutoModel.from_pretrained(model_dir, **opts, **{dtype_key: torch.float16})
    model = model.to("cuda:0")
    model.eval()
    assert not model.training

    param_dtypes = {str(p.dtype) for p in model.parameters()}
    assert "torch.bfloat16" not in param_dtypes, f"BF16 is forbidden, found {param_dtypes}"
    assert all(p.dtype == torch.float16 for p in model.parameters()), f"Expected strict FP16 weights, got {param_dtypes}"

    causal = model_key.startswith("qwen")
    if causal:
        model.config.use_cache = False
        assert model.config.use_cache is False

    device = model.get_input_embeddings().weight.device
    assert device.type == "cuda", str(device)

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "transformers": tf_ver,
        "tokenizers": tokenizers.__version__,
        "precision": "torch.float16",
        "bf16_forbidden": True,
        "batch_size": 1,
        "use_cache": False if causal else "n/a",
        "pooling": "masked_mean_max_fp32",
    }
    return model, tok, device, causal, env_info


def encode_one(
    model,
    tok,
    device: torch.device,
    causal: bool,
    prefix: str,
    expected_sha: str,
    expected_tok: int,
    expected_dim: int,
) -> np.ndarray:
    assert sha256_text(prefix) == expected_sha, "Actual encoder input prefix SHA-256 mismatch"
    batch = tok(
        prefix,
        add_special_tokens=True,
        padding=False,
        truncation=False,
        return_tensors="pt",
    )
    seq_len = int(batch["input_ids"].shape[-1])
    assert batch["input_ids"].shape == (1, expected_tok), (batch["input_ids"].shape, expected_tok)
    assert 0 < seq_len <= TOKEN_CAP, seq_len
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.no_grad():
        if causal:
            result = model(**batch, use_cache=False)
        else:
            result = model(**batch)
        hidden = result.last_hidden_state.float()
        mask = batch["attention_mask"][..., None].bool()
        mean = (hidden * mask).sum(1) / mask.sum(1)
        maximum = hidden.masked_fill(~mask, -1e9).amax(1)
        vector = torch.cat([mean, maximum], dim=-1)

    assert vector.shape == (1, expected_dim), (vector.shape, expected_dim)
    arr = vector[0].float().cpu().numpy()
    assert arr.dtype == np.float32 and np.isfinite(arr).all(), "Non-finite embedding output"
    return arr


def update_smoke_summary(path: Path, model_key: str, entry: dict[str, object]) -> None:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"protocol": "v53_shared_visible_prefix_smoke_test", "vram_gate_gb": 6.2, "models": {}}
    data["models"][model_key] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_smoke(args: argparse.Namespace) -> None:
    panels, texts = read_corpora(args.hdp_dir)
    shared = json.loads(args.local_shared_json.read_text(encoding="utf-8"))
    smoke_pids = shared["smoke_dev21_pairs"]
    assert len(smoke_pids) == 8
    rec_by_fid = {r["file_id"]: r for r in shared["records"] if r["cohort_key"] == "dev21"}

    smoke_fids = [f"{pid}::buggy" for pid in smoke_pids] + [f"{pid}::clean" for pid in smoke_pids]
    assert len(smoke_fids) == 16

    free_before_b, total_b = torch.cuda.mem_get_info()
    t0 = time.perf_counter()
    model, tok, device, causal, env_info = load_model_and_tokenizer(args.model, args.model_dir, args.hf_home)
    load_sec = time.perf_counter() - t0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    dim = MODEL_DIMS[args.model]
    tok_key = "shared_tokens_jina" if args.model == "jina_code_v2" else "shared_tokens_qwen"

    vecs = np.empty((16, dim), dtype=np.float32)
    tested_toks = []
    tested_chars = []
    t_run = time.perf_counter()
    oom_error = ""
    all_finite = False
    try:
        for i, fid in enumerate(smoke_fids):
            rec = rec_by_fid[fid]
            prefix = texts["dev21"][fid][: int(rec["shared_chars"])]
            vecs[i] = encode_one(
                model,
                tok,
                device,
                causal,
                prefix,
                rec["prefix_sha256"],
                int(rec[tok_key]),
                dim,
            )
            tested_toks.append(int(rec[tok_key]))
            tested_chars.append(int(rec["shared_chars"]))
        torch.cuda.synchronize()
        all_finite = bool(np.isfinite(vecs).all())
    except RuntimeError as exc:
        oom_error = f"{type(exc).__name__}: {exc}"
    run_sec = time.perf_counter() - t_run

    peak_alloc_b = int(torch.cuda.max_memory_allocated(device))
    peak_res_b = int(torch.cuda.max_memory_reserved(device))
    free_after_b, _ = torch.cuda.mem_get_info()
    peak_alloc_gb = peak_alloc_b / (1024.0 ** 3)
    peak_res_gb = peak_res_b / (1024.0 ** 3)

    passed = (
        oom_error == ""
        and all_finite
        and peak_alloc_gb <= args.vram_limit_gb
        and peak_res_gb <= args.vram_limit_gb
    )

    smoke_dir = args.local_work_dir / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    if all_finite and oom_error == "":
        np.savez(
            smoke_dir / f"{args.model}_smoke_dev21.npz",
            embedding=vecs,
            file_ids=smoke_fids,
            token_counts=np.array(tested_toks, dtype=np.int64),
        )

    summary = {
        "model": args.model,
        "revision": MODEL_REVS[args.model],
        "environment": env_info,
        "n_pairs": 8,
        "n_files": 16,
        "smoke_dev21_pairs": smoke_pids,
        "tested_chars_min": int(min(tested_chars)) if tested_chars else 0,
        "tested_chars_max": int(max(tested_chars)) if tested_chars else 0,
        "tested_tokens_min": int(min(tested_toks)) if tested_toks else 0,
        "tested_tokens_max": int(max(tested_toks)) if tested_toks else 0,
        "all_16_finite": all_finite,
        "zero_oom": oom_error == "",
        "error": oom_error,
        "gpu_total_gib": round(total_b / (1024.0 ** 3), 4),
        "gpu_free_before_gib": round(free_before_b / (1024.0 ** 3), 4),
        "gpu_free_after_gib": round(free_after_b / (1024.0 ** 3), 4),
        "peak_allocated_mib": round(peak_alloc_b / (1024.0 ** 2), 2),
        "peak_reserved_mib": round(peak_res_b / (1024.0 ** 2), 2),
        "peak_allocated_gib": round(peak_alloc_gb, 4),
        "peak_reserved_gib": round(peak_res_gb, 4),
        "vram_limit_gb": args.vram_limit_gb,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(run_sec, 2),
        "passed_gate": passed,
    }
    if args.smoke_summary_out is not None:
        update_smoke_summary(args.smoke_summary_out, args.model, summary)

    print(
        f"[smoke:{args.model}] passed={passed} alloc={peak_alloc_gb:.3f}GiB res={peak_res_gb:.3f}GiB "
        f"(limit {args.vram_limit_gb}GiB) max_tok={summary['tested_tokens_max']} finite={all_finite} "
        f"load={load_sec:.1f}s run={run_sec:.1f}s",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(f"Smoke test FAILED for {args.model}: {summary}")


def run_full(args: argparse.Namespace) -> None:
    assert args.smoke_summary_out is not None and args.smoke_summary_out.is_file(), "Smoke summary required before full run"
    smoke_all = json.loads(args.smoke_summary_out.read_text(encoding="utf-8"))
    assert args.model in smoke_all.get("models", {}), f"Missing smoke result for {args.model}"
    assert smoke_all["models"][args.model]["passed_gate"] is True, f"Smoke gate did not pass for {args.model}"

    panels, texts = read_corpora(args.hdp_dir)
    shared = json.loads(args.local_shared_json.read_text(encoding="utf-8"))
    rec_by_cohort: dict[str, list[dict[str, object]]] = {"dev21": [], "holdout1": [], "holdout2": []}
    for r in shared["records"]:
        rec_by_cohort[r["cohort_key"]].append(r)

    emb_dir = args.local_work_dir / "embeddings"
    ckpt_dir = args.local_work_dir / "checkpoints"
    emb_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model, tok, device, causal, env_info = load_model_and_tokenizer(args.model, args.model_dir, args.hf_home)
    load_sec = time.perf_counter() - t0
    dim = MODEL_DIMS[args.model]
    tok_key = "shared_tokens_jina" if args.model == "jina_code_v2" else "shared_tokens_qwen"

    cohort_reports: dict[str, object] = {}
    all_prefix_shas_fed: list[str] = []

    for cohort_key in ("dev21", "holdout1", "holdout2"):
        recs = rec_by_cohort[cohort_key]
        n = len(recs)
        fids = [r["file_id"] for r in recs]
        assert fids == list(texts[cohort_key]), (args.model, cohort_key, "order mismatch")

        final_path = emb_dir / f"{args.model}_{cohort_key}.npz"
        partial_path = ckpt_dir / f"{args.model}_{cohort_key}_partial.npz"

        if final_path.is_file():
            with np.load(final_path, allow_pickle=False) as d:
                assert d["file_ids"].tolist() == fids
                assert d["prefix_sha256"].tolist() == [r["prefix_sha256"] for r in recs]
                assert d["embedding"].shape == (n, dim) and np.isfinite(d["embedding"]).all()
                md = json.loads(str(d["metadata"]))
            all_prefix_shas_fed.extend([r["prefix_sha256"] for r in recs])
            cohort_reports[cohort_key] = md
            print(f"[full:{args.model}] Validated existing {final_path.name}", flush=True)
            continue

        output = np.empty((n, dim), dtype=np.float32)
        done = 0
        if partial_path.is_file():
            with np.load(partial_path, allow_pickle=False) as pd_ckpt:
                prev_done = int(pd_ckpt["done"])
                if prev_done > 0 and pd_ckpt["file_ids"].tolist() == fids:
                    output[:prev_done] = pd_ckpt["embedding"][:prev_done]
                    done = prev_done
                    print(f"[full:{args.model}] Resuming {cohort_key} from {done}/{n}", flush=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()

        for i in range(done, n):
            r = recs[i]
            fid = r["file_id"]
            prefix = texts[cohort_key][fid][: int(r["shared_chars"])]
            output[i] = encode_one(
                model,
                tok,
                device,
                causal,
                prefix,
                r["prefix_sha256"],
                int(r[tok_key]),
                dim,
            )
            if (i + 1) % args.chunk_size == 0 or (i + 1) == n:
                tmp_ckpt = ckpt_dir / f"{args.model}_{cohort_key}_partial.tmp.npz"
                np.savez(tmp_ckpt, embedding=output, file_ids=fids, done=np.int64(i + 1))
                os.replace(tmp_ckpt, partial_path)
                print(
                    f"[full:{args.model}] {cohort_key} {i+1}/{n} in {time.perf_counter()-tick:.1f}s "
                    f"(peak_res={torch.cuda.max_memory_reserved(device)/(1024**3):.2f}GiB)",
                    flush=True,
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        assert np.isfinite(output).all(), (args.model, cohort_key, "non-finite full output")
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)

        p_shas = [r["prefix_sha256"] for r in recs]
        o_shas = [r["orig_sha256"] for r in recs]
        t_cnts = [int(r[tok_key]) for r in recs]
        s_chars = [int(r["shared_chars"]) for r in recs]
        all_prefix_shas_fed.extend(p_shas)

        md = {
            "model_key": args.model,
            "revision": MODEL_REVS[args.model],
            "cohort": cohort_key,
            "dimension": dim,
            "files": n,
            "char_cap": CHAR_CAP,
            "token_cap": TOKEN_CAP,
            "truncation_during_encoding": False,
            "max_shared_tokens": max(t_cnts),
            "min_shared_tokens": min(t_cnts),
            "peak_allocated_gib": round(peak_alloc_gb, 4),
            "peak_reserved_gib": round(peak_res_gb, 4),
            "encoding_seconds": round(elapsed, 2),
            "ordered_prefix_sha256_digest": digest_list(p_shas),
            "environment": env_info,
        }
        tmp_final = emb_dir / f"{args.model}_{cohort_key}.tmp.npz"
        np.savez(
            tmp_final,
            embedding=output,
            file_ids=fids,
            source_sha256=o_shas,
            prefix_sha256=p_shas,
            shared_chars=np.array(s_chars, dtype=np.int64),
            token_counts=np.array(t_cnts, dtype=np.int64),
            metadata=json.dumps(md),
        )
        os.replace(tmp_final, final_path)
        md["npz_sha256"] = sha256_file(final_path)
        cohort_reports[cohort_key] = md
        if partial_path.is_file():
            partial_path.unlink()
        print(
            f"[full:{args.model}] Saved {final_path.name}: {n}x{dim}, "
            f"peak_res={peak_res_gb:.3f}GiB, time={elapsed:.1f}s",
            flush=True,
        )

    overall_digest = digest_list(all_prefix_shas_fed)
    assert overall_digest == shared["ordered_shared_prefix_sha256_digest"], "Overall prefix digest mismatch!"
    report = {
        "model": args.model,
        "revision": MODEL_REVS[args.model],
        "load_seconds": round(load_sec, 2),
        "environment": env_info,
        "ordered_shared_prefix_sha256_digest": overall_digest,
        "cohorts": cohort_reports,
    }
    rep_path = args.local_work_dir / f"encode_summary_{args.model}.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[full:{args.model}] Complete -> {rep_path.name}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["jina_code_v2", "qwen25_coder_1_5b"], required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--hdp-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--local-shared-json", type=Path, required=True)
    parser.add_argument("--local-work-dir", type=Path, required=True)
    parser.add_argument("--smoke-summary-out", type=Path, default=None)
    parser.add_argument("--hf-home", type=Path, default=None)
    parser.add_argument("--vram-limit-gb", type=float, default=6.2)
    parser.add_argument("--chunk-size", type=int, default=50)
    args = parser.parse_args()

    if args.mode == "smoke":
        run_smoke(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
