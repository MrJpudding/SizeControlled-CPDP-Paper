"""Parameterized label-free shared-visible-prefix budget builder and cross-verifier (v53).

Strictly read-only over external pair/source tables, Phase-2 embedding caches, and
pinned local offline tokenizers. Runs each tokenizer in its own process (to keep
Jina's Phase-2 legacy transformers runtime isolated from Qwen's main runtime),
merges candidate character cutoffs, cross-verifies the exact shared character
prefix in BOTH tokenizers without normalization or post-slice truncation, and
exports de-identified budget records to source/evidence/ plus full per-file hash
ledgers strictly outside the distribution archive.

Zero hardcoded machine paths, zero network calls, zero source text bundled.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PANEL_SPECS = {
    "dev21": ("dev21", "01_sealed_legacy_and_core/modern_sod_bench/outputs/modern_sod_bench", 200, 21),
    "holdout1": ("H1", "01_sealed_legacy_and_core/reconstruct_p2/p2a_holdout", 80, 8),
    "holdout2": ("H2", "03_p5_remediation/step2_holdout2/holdout2", 160, 16),
}

EXPECTED_PANEL_HASHES = {
    "dev21": {
        "pairs_csv": "168958533a50c4f06e735e5dc682daf9e770b6d399c3d487970f94bea8fa6508",
        "sources_jsonl": "8c1776d711e91d1f75af6abb0a0a157d44f0dd600ff8cb868ab0d05d71fa55b5",
    },
    "holdout1": {
        "pairs_csv": "c3affcafe3776a78634a96ca43aef4e83e5002e03c3106aec2df1c459c93a5a1",
        "sources_jsonl": "f364ffef28e9293ef3d2c8c032e477a382c1d14a1375c661fdf08b02b76afb4c",
    },
    "holdout2": {
        "pairs_csv": "e92b065e5fce3bfeb940a8d850b0f89915e8ab3050c015b51c2fdaffd634ab72",
        "sources_jsonl": "a6ed1ffac107f5e7a8ec548866659bb4b3bedb5facd5026c733238a1d5e27a93",
    },
}

EXPECTED_P2_EMB_HASHES = {
    "jina_code_v2": {
        "dev21": "6f0cc5aa21ea96d5860215ed041270ff329a73a2436e394fa6ce8e150edb5314",
        "holdout1": "923991ac4b6105f4ca7082c78365a0d95f89b1e1fcd832efc8bf2e8a7ec16573",
        "holdout2": "214d05aeaf669c229917148d7d877ae1bc87fb7ff68e17cbd97c01f960383222",
    },
    "qwen25_coder_1_5b": {
        "dev21": "af21c00656bdc80cbdce07698e009c7fb8b0e754f3ac762a6fd06039b0712633",
        "holdout1": "c8517ac2029b567293347be1c25d2c2ff66c4cda473e0036e21800a2b95b6f25",
        "holdout2": "42410b03332c21682053ef06c5fe3e0b3f48d383c632dbde847870eafc2d932c",
    },
}

CHAR_CAP = 4096
TOKEN_CAP = 1024
STEP_CHARS = 128
JINA_CODE_REV = "3baf9e3ac750e76e8edd3019170176884695fb94"
MODEL_REVS = {
    "jina_code_v2": "516f4baf13dec4ddddda8631e019b5737c8bc250",
    "qwen25_coder_1_5b": "df3ce67c0e24480f20468b6ef2894622d69eb73b",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_list(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def read_corpora(hdp_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]]]:
    panels: dict[str, pd.DataFrame] = {}
    texts: dict[str, dict[str, str]] = {}
    for key, (_, rel_prefix, n_expected, repos_expected) in PANEL_SPECS.items():
        prefix = hdp_dir / rel_prefix
        pairs_path = prefix.with_name(prefix.name + "_pairs.csv")
        src_path = prefix.with_name(prefix.name + "_sources.jsonl")
        assert sha256_file(pairs_path) == EXPECTED_PANEL_HASHES[key]["pairs_csv"], (key, "pairs_csv sha mismatch")
        assert sha256_file(src_path) == EXPECTED_PANEL_HASHES[key]["sources_jsonl"], (key, "sources_jsonl sha mismatch")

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
    return panels, texts


def load_offline_tokenizer(model_key: str, model_dir: Path, hf_home: Path | None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if hf_home is not None:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
        os.environ["HF_MODULES_CACHE"] = str(hf_home / "modules")

    from transformers import AutoTokenizer, __version__ as tf_ver
    import tokenizers

    opts: dict[str, object] = {"local_files_only": True}
    if model_key == "jina_code_v2":
        opts["trust_remote_code"] = True
        opts["code_revision"] = JINA_CODE_REV
    tok = AutoTokenizer.from_pretrained(model_dir, **opts)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.pad_token is not None
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "transformers": tf_ver,
        "tokenizers": tokenizers.__version__,
    }
    return tok, env_info


def count_tokens(tok, text: str) -> int:
    enc = tok(text, add_special_tokens=True, truncation=False, verbose=False)
    return int(len(enc["input_ids"]))


def step_down_cutoff(tok, text: str, start_c: int) -> tuple[int, int]:
    c = start_c
    t = count_tokens(tok, text[:c])
    while t > TOKEN_CAP:
        c -= STEP_CHARS if c > STEP_CHARS else 1
        assert c > 0, "Prefix shrank to 0 characters while still exceeding token cap"
        t = count_tokens(tok, text[:c])
    return c, t


def cmd_candidate(args: argparse.Namespace) -> None:
    panels, texts = read_corpora(args.hdp_dir)
    tok, env_info = load_offline_tokenizer(args.model, args.model_dir, args.hf_home)

    records: list[dict[str, object]] = []
    for cohort_key, (cohort_tag, _, n_pairs, _) in PANEL_SPECS.items():
        frame = panels[cohort_key]
        text_map = texts[cohort_key]
        npz_path = args.p2_dir / "embeddings" / f"{args.model}_{cohort_key}.npz"
        assert sha256_file(npz_path) == EXPECTED_P2_EMB_HASHES[args.model][cohort_key], (args.model, cohort_key)

        with np.load(npz_path, allow_pickle=False) as data:
            p2_ids = [str(x) for x in data["file_ids"].tolist()]
            p2_shas = [str(x) for x in data["source_sha256"].tolist()]
            p2_toks = [int(x) for x in data["token_counts"].tolist()]
            md = json.loads(str(data["metadata"]))
            assert md["model_key"] == args.model and md["revision"] == MODEL_REVS[args.model]

        expected_ids = [f"{pid}::buggy" for pid in frame.index] + [f"{pid}::clean" for pid in frame.index]
        assert p2_ids == expected_ids == list(text_map), (args.model, cohort_key, "file_ids mismatch")
        assert len(p2_ids) == 2 * n_pairs

        for idx, fid in enumerate(expected_ids):
            pid, side = fid.split("::")
            row = frame.loc[pid]
            text = text_map[fid]
            orig_sha = sha256_text(text)
            assert orig_sha == p2_shas[idx], (args.model, cohort_key, fid, "orig sha256 mismatch vs P2")

            orig_tok = count_tokens(tok, text)
            assert orig_tok == p2_toks[idx], (args.model, cohort_key, fid, orig_tok, p2_toks[idx])

            orig_chars = len(text)
            c0 = min(orig_chars, CHAR_CAP)
            cand_c, cand_t = step_down_cutoff(tok, text, c0)
            prefix = text[:cand_c]
            records.append(
                {
                    "cohort_key": cohort_key,
                    "cohort": cohort_tag,
                    "file_id": fid,
                    "pair_id": str(pid),
                    "side": side,
                    "repo": str(row["repo"]),
                    "language": str(row["language"]),
                    "sloc": int(row[f"sloc_{side}"]),
                    "buggy_is_shorter": int(bool(row["buggy_is_shorter"])),
                    "orig_chars": orig_chars,
                    "orig_sha256": orig_sha,
                    "orig_tokens": orig_tok,
                    "cand_chars": cand_c,
                    "cand_tokens": cand_t,
                    "cand_prefix_sha256": sha256_text(prefix),
                }
            )

    assert len(records) == 880, len(records)
    out = {
        "model": args.model,
        "revision": MODEL_REVS[args.model],
        "char_cap": CHAR_CAP,
        "token_cap": TOKEN_CAP,
        "step_chars": STEP_CHARS,
        "environment": env_info,
        "verified_all_880_orig_sha256_against_p2": True,
        "verified_all_880_orig_tokens_against_p2": True,
        "n_files": len(records),
        "records": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[candidate:{args.model}] Verified 880/880 orig sha256 & P2 token_counts; "
        f"min_cand_chars={min(r['cand_chars'] for r in records)}, "
        f"max_cand_tokens={max(r['cand_tokens'] for r in records)} -> {args.out_json.name}",
        flush=True,
    )


def cmd_merge_cutoffs(args: argparse.Namespace) -> None:
    cj = json.loads(args.cand_jina.read_text(encoding="utf-8"))
    cq = json.loads(args.cand_qwen.read_text(encoding="utf-8"))
    rj, rq = cj["records"], cq["records"]
    assert len(rj) == len(rq) == 880
    proposed = []
    for a, b in zip(rj, rq, strict=True):
        for k in ("cohort_key", "cohort", "file_id", "pair_id", "side", "repo", "language", "sloc", "buggy_is_shorter", "orig_chars", "orig_sha256"):
            assert a[k] == b[k], (k, a[k], b[k])
        c_shared = min(int(a["cand_chars"]), int(b["cand_chars"]))
        proposed.append(
            {
                "cohort_key": a["cohort_key"],
                "file_id": a["file_id"],
                "orig_sha256": a["orig_sha256"],
                "orig_chars": int(a["orig_chars"]),
                "shared_chars": c_shared,
            }
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"n_files": 880, "cutoffs": proposed}, indent=2) + "\n", encoding="utf-8")
    print(f"[merge-cutoffs] Merged 880 cutoffs -> {args.out_json.name}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    panels, texts = read_corpora(args.hdp_dir)
    tok, env_info = load_offline_tokenizer(args.model, args.model_dir, args.hf_home)
    prop = json.loads(args.cutoffs_json.read_text(encoding="utf-8"))["cutoffs"]
    assert len(prop) == 880

    verified = []
    n_exceeded = 0
    for item in prop:
        cohort_key = item["cohort_key"]
        fid = item["file_id"]
        c_shared = int(item["shared_chars"])
        text = texts[cohort_key][fid]
        assert sha256_text(text) == item["orig_sha256"] and len(text) == int(item["orig_chars"])
        assert 0 < c_shared <= min(len(text), CHAR_CAP)

        prefix = text[:c_shared]
        p_sha = sha256_text(prefix)
        t_actual = count_tokens(tok, prefix)
        ok = t_actual <= TOKEN_CAP
        next_c = c_shared
        if not ok:
            n_exceeded += 1
            next_c, _ = step_down_cutoff(tok, text, c_shared)
        verified.append(
            {
                "cohort_key": cohort_key,
                "file_id": fid,
                "shared_chars": c_shared,
                "prefix_sha256": p_sha,
                "shared_tokens": t_actual,
                "within_token_cap": ok,
                "suggested_next_chars": next_c,
            }
        )

    out = {
        "model": args.model,
        "revision": MODEL_REVS[args.model],
        "environment": env_info,
        "n_files": len(verified),
        "n_exceeded_token_cap": n_exceeded,
        "max_shared_tokens": max(v["shared_tokens"] for v in verified),
        "min_shared_tokens": min(v["shared_tokens"] for v in verified),
        "records": verified,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[verify:{args.model}] Verified 880 shared prefixes: exceeded={n_exceeded}, "
        f"tokens=[{out['min_shared_tokens']}, {out['max_shared_tokens']}] -> {args.out_json.name}",
        flush=True,
    )


def select_smoke_pairs(df_files: pd.DataFrame) -> list[str]:
    """Deterministic label-free selection of 8 Dev-21 pairs covering longest inputs."""
    dev = df_files[df_files["cohort"] == "dev21"].copy()
    piv_j = dev.pivot(index="pair_id", columns="side", values="shared_tokens_jina")
    piv_q = dev.pivot(index="pair_id", columns="side", values="shared_tokens_qwen")
    piv_c = dev.pivot(index="pair_id", columns="side", values="shared_chars")
    stats = pd.DataFrame(
        {
            "pair_id": piv_j.index,
            "max_tj": np.maximum(piv_j["buggy"].to_numpy(), piv_j["clean"].to_numpy()),
            "max_tq": np.maximum(piv_q["buggy"].to_numpy(), piv_q["clean"].to_numpy()),
            "max_ch": np.maximum(piv_c["buggy"].to_numpy(), piv_c["clean"].to_numpy()),
        }
    )
    stats["max_tok_any"] = np.maximum(stats["max_tj"], stats["max_tq"])

    chosen: list[str] = []
    for col in ("max_tj", "max_tq", "max_ch"):
        top = stats.sort_values([col, "max_tok_any", "max_ch", "pair_id"], ascending=[False, False, False, True]).iloc[0]
        pid = str(top["pair_id"])
        if pid not in chosen:
            chosen.append(pid)

    ordered = stats.sort_values(["max_tok_any", "max_ch", "max_tj", "max_tq", "pair_id"], ascending=[False, False, False, False, True])
    for pid in ordered["pair_id"].astype(str):
        if pid not in chosen:
            chosen.append(pid)
        if len(chosen) == 8:
            break
    assert len(chosen) == 8
    return chosen


def cmd_finalize(args: argparse.Namespace) -> None:
    cj = json.loads(args.cand_jina.read_text(encoding="utf-8"))
    cq = json.loads(args.cand_qwen.read_text(encoding="utf-8"))
    vj = json.loads(args.ver_jina.read_text(encoding="utf-8"))
    vq = json.loads(args.ver_qwen.read_text(encoding="utf-8"))

    assert vj["n_exceeded_token_cap"] == 0, f"Jina still has {vj['n_exceeded_token_cap']} files > {TOKEN_CAP}"
    assert vq["n_exceeded_token_cap"] == 0, f"Qwen still has {vq['n_exceeded_token_cap']} files > {TOKEN_CAP}"

    rows_anon: list[dict[str, object]] = []
    rows_local: list[dict[str, object]] = []

    for aj, aq, bj, bq in zip(cj["records"], cq["records"], vj["records"], vq["records"], strict=True):
        assert aj["file_id"] == aq["file_id"] == bj["file_id"] == bq["file_id"]
        assert aj["orig_sha256"] == aq["orig_sha256"]
        assert int(bj["shared_chars"]) == int(bq["shared_chars"])
        assert bj["prefix_sha256"] == bq["prefix_sha256"], (aj["file_id"], "prefix hash mismatch!")

        orig_c = int(aj["orig_chars"])
        sh_c = int(bj["shared_chars"])
        tj = int(bj["shared_tokens"])
        tq = int(bq["shared_tokens"])
        assert 0 < sh_c <= min(orig_c, CHAR_CAP)
        assert 0 < tj <= TOKEN_CAP and 0 < tq <= TOKEN_CAP

        c0 = min(orig_c, CHAR_CAP)
        cj_c = int(aj["cand_chars"])
        cq_c = int(aq["cand_chars"])
        if sh_c == orig_c:
            limiter = "none"
        elif sh_c == CHAR_CAP and cj_c == CHAR_CAP and cq_c == CHAR_CAP:
            limiter = "char_cap_only"
        elif cj_c < cq_c:
            limiter = "jina"
        elif cq_c < cj_c:
            limiter = "qwen"
        else:
            limiter = "both"

        rows_anon.append(
            {
                "cohort": aj["cohort"],
                "pair_id": aj["pair_id"],
                "side": aj["side"],
                "repo": aj["repo"],
                "language": aj["language"],
                "sloc": int(aj["sloc"]),
                "buggy_is_shorter": int(aj["buggy_is_shorter"]),
                "orig_chars": orig_c,
                "orig_tokens_jina": int(aj["orig_tokens"]),
                "orig_tokens_qwen": int(aq["orig_tokens"]),
                "cand_chars_jina": cj_c,
                "cand_chars_qwen": cq_c,
                "shared_chars": sh_c,
                "shared_tokens_jina": tj,
                "shared_tokens_qwen": tq,
                "char_coverage": sh_c / orig_c,
                "untruncated": int(sh_c == orig_c),
                "hit_4096_char_cap": int(orig_c > CHAR_CAP),
                "reduced_below_4096_by_token_cap": int(sh_c < c0),
                "limiting_tokenizer": limiter,
                "input_text_hash_equal": 1,
            }
        )
        rows_local.append(
            {
                "cohort_key": aj["cohort_key"],
                "cohort": aj["cohort"],
                "file_id": aj["file_id"],
                "pair_id": aj["pair_id"],
                "side": aj["side"],
                "orig_chars": orig_c,
                "orig_sha256": aj["orig_sha256"],
                "shared_chars": sh_c,
                "prefix_sha256": bj["prefix_sha256"],
                "shared_tokens_jina": tj,
                "shared_tokens_qwen": tq,
            }
        )

    assert len(rows_anon) == 880
    df = pd.DataFrame(rows_anon)
    smoke_pairs = select_smoke_pairs(df)

    out_dir = args.out_dir.resolve()
    files_csv = out_dir / "budget53_files.csv"
    df.to_csv(files_csv, index=False)

    local_payload = {
        "protocol": "v53_shared_visible_prefix_budget",
        "char_cap": CHAR_CAP,
        "token_cap": TOKEN_CAP,
        "step_chars": STEP_CHARS,
        "n_files": 880,
        "smoke_dev21_pairs": smoke_pairs,
        "ordered_orig_sha256_digest": digest_list([r["orig_sha256"] for r in rows_local]),
        "ordered_shared_prefix_sha256_digest": digest_list([r["prefix_sha256"] for r in rows_local]),
        "records": rows_local,
    }
    args.out_local_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_local_json.write_text(json.dumps(local_payload, indent=2) + "\n", encoding="utf-8")

    cohort_summary: dict[str, object] = {}
    for scope_name, sub in [
        ("dev21", df[df["cohort"] == "dev21"]),
        ("H1", df[df["cohort"] == "H1"]),
        ("H2", df[df["cohort"] == "H2"]),
        ("Pooled", df[df["cohort"].isin(["H1", "H2"])]),
        ("All880", df),
    ]:
        cohort_summary[scope_name] = {
            "n_files": int(len(sub)),
            "n_untruncated_files": int(sub["untruncated"].sum()),
            "pct_untruncated_files": float(100.0 * sub["untruncated"].mean()),
            "n_truncated_files": int((sub["untruncated"] == 0).sum()),
            "pct_truncated_files": float(100.0 * (sub["untruncated"] == 0).mean()),
            "mean_char_coverage": float(sub["char_coverage"].mean()),
            "median_char_coverage": float(sub["char_coverage"].median()),
            "min_char_coverage": float(sub["char_coverage"].min()),
            "shared_chars_min": int(sub["shared_chars"].min()),
            "shared_chars_median": float(sub["shared_chars"].median()),
            "shared_chars_max": int(sub["shared_chars"].max()),
            "shared_tokens_jina_min": int(sub["shared_tokens_jina"].min()),
            "shared_tokens_jina_median": float(sub["shared_tokens_jina"].median()),
            "shared_tokens_jina_max": int(sub["shared_tokens_jina"].max()),
            "shared_tokens_qwen_min": int(sub["shared_tokens_qwen"].min()),
            "shared_tokens_qwen_median": float(sub["shared_tokens_qwen"].median()),
            "shared_tokens_qwen_max": int(sub["shared_tokens_qwen"].max()),
            "limiting_counts": {k: int(v) for k, v in sub["limiting_tokenizer"].value_counts().sort_index().items()},
        }

    meta = {
        "protocol": "v53_shared_visible_prefix_budget",
        "budget_rule": {
            "unicode_codepoints_no_normalization": True,
            "initial_char_cap": CHAR_CAP,
            "max_tokens_including_special": TOKEN_CAP,
            "step_down_chars": STEP_CHARS,
            "tail_step_down_chars": 1,
            "label_free": True,
            "no_post_slice_truncation": True,
        },
        "tokenizer_environments": {
            "jina_code_v2": vj["environment"],
            "qwen25_coder_1_5b": vq["environment"],
        },
        "verification": {
            "n_files_total": 880,
            "all_880_orig_sha256_matched_p2": True,
            "all_880_orig_tokens_matched_p2": True,
            "all_880_shared_prefix_hashes_equal_between_tokenizers": True,
            "all_880_jina_tokens_le_1024": True,
            "all_880_qwen_tokens_le_1024": True,
            "ordered_orig_sha256_digest": local_payload["ordered_orig_sha256_digest"],
            "ordered_shared_prefix_sha256_digest_jina": digest_list([r["prefix_sha256"] for r in vj["records"]]),
            "ordered_shared_prefix_sha256_digest_qwen": digest_list([r["prefix_sha256"] for r in vq["records"]]),
        },
        "smoke_dev21_pairs": smoke_pairs,
        "cohort_summary": cohort_summary,
        "outputs": {
            "budget53_files_csv_sha256": sha256_file(files_csv),
            "budget53_files_rows": int(len(df)),
        },
    }
    meta_path = out_dir / "budget53_budget_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[finalize] Saved {files_csv.name} (880 rows) and {meta_path.name}; "
        f"All880 untruncated={cohort_summary['All880']['n_untruncated_files']}/880, "
        f"mean_char_cov={cohort_summary['All880']['mean_char_coverage']:.4f}, "
        f"smoke_pairs={smoke_pairs}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cand = sub.add_parser("candidate")
    p_cand.add_argument("--model", choices=["jina_code_v2", "qwen25_coder_1_5b"], required=True)
    p_cand.add_argument("--hdp-dir", type=Path, required=True)
    p_cand.add_argument("--p2-dir", type=Path, required=True)
    p_cand.add_argument("--model-dir", type=Path, required=True)
    p_cand.add_argument("--out-json", type=Path, required=True)
    p_cand.add_argument("--hf-home", type=Path, default=None)

    p_m = sub.add_parser("merge-cutoffs")
    p_m.add_argument("--cand-jina", type=Path, required=True)
    p_m.add_argument("--cand-qwen", type=Path, required=True)
    p_m.add_argument("--out-json", type=Path, required=True)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--model", choices=["jina_code_v2", "qwen25_coder_1_5b"], required=True)
    p_ver.add_argument("--hdp-dir", type=Path, required=True)
    p_ver.add_argument("--model-dir", type=Path, required=True)
    p_ver.add_argument("--cutoffs-json", type=Path, required=True)
    p_ver.add_argument("--out-json", type=Path, required=True)
    p_ver.add_argument("--hf-home", type=Path, default=None)

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--cand-jina", type=Path, required=True)
    p_fin.add_argument("--cand-qwen", type=Path, required=True)
    p_fin.add_argument("--ver-jina", type=Path, required=True)
    p_fin.add_argument("--ver-qwen", type=Path, required=True)
    p_fin.add_argument("--out-local-json", type=Path, required=True)
    p_fin.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)

    args = parser.parse_args()
    if args.cmd == "candidate":
        cmd_candidate(args)
    elif args.cmd == "merge-cutoffs":
        cmd_merge_cutoffs(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "finalize":
        cmd_finalize(args)


if __name__ == "__main__":
    main()
