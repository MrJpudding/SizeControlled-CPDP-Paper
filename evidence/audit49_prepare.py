"""Parameterized read-only local builder for the v50 Priority-4 human audit prep.

Prepares MATERIALS AND METHODS ONLY for a future independent dual-rater human
audit of candidate-fix validity on the 119-pair census slice (39 historical ties
+ 80 strict history-vs-UniXcoder disagreements) from the 240 frozen modern pairs.

SECURITY, BLINDING, AND INTEGRITY GUARANTEES (v50 PATCH):
- ZERO AI-generated labels, ZERO simulated annotations, ZERO fabricated
  agreement rates or kappa statistics. Both rater CSVs and the adjudication
  sheet are written strictly BLANK.
- Independent 256-bit private random keys generated from the local OS CSPRNG
  (`secrets.token_bytes(32)`) separately for Rater A, Rater B, and Adjudication,
  producing independent orderings via HMAC-SHA256 in distinct role namespaces
  (`audit49:rater_A`, `audit49:rater_B`, `audit49:adjudication`).
- ZERO hardcoded ordering seeds in this script or anywhere in the distribution
  archive. Private keys are stored ONLY in
  `<local_audit_dir>/admin_restricted/private_randomization_keys.json` and are
  NEVER printed to stdout/stderr, NEVER bundled into `source/` or ZIP, NEVER
  written into rater directories, and NEVER echoed into manifests or reports.
- Default NO-OVERWRITE protection: refuses to overwrite any existing key,
  mapping, manifest, blank sheet, or case file unless the administrator passes
  `--overwrite-existing` explicitly; even with `--overwrite-existing`, ALWAYS
  refuses unconditionally if any existing annotation/adjudication sheet contains
  a non-empty cell. Explicit deterministic local rebuild is supported via
  `--keys-file <path-to-private_randomization_keys.json>`.
- Public statistics and sample selection (`--sanitized-out`, `--sanitized-only`,
  and offline `audit49.py`) depend SOLELY on frozen bundled tables and read-only
  external checks, completely independent of private randomization.
- Strictly self-contained standalone rater folders (`rater_A/` for Rater A only,
  `rater_B/` for Rater B only) with complete Chinese category & operating guides
  inside each rater directory, ZERO upward references (`../`), and ZERO mention
  of strata, models, history counts, prior audits, or the other rater. All
  stratification/model/adjudication documentation lives strictly inside
  `admin_restricted/MANUAL_ADMIN_ZH.md`.
- Does NOT claim double-blinding from key confidentiality: code identifiers and
  APIs may still allow a human rater to recognize a project or context.
- Case files are written strictly in anonymized `RA_001..119` / `RB_001..119`
  order (never iterating original `pair_id` order and renaming), and all rater
  files have their `atime`/`mtime` normalized to a single fixed UTC epoch
  (`2026-01-01T00:00:00Z`) so write order and timestamps never expose original
  sample order.
- Strictly read-only local Git (`--no-optional-locks --no-lazy-fetch`,
  GIT_TERMINAL_PROMPT=0, GIT_OPTIONAL_LOCKS=0): ZERO fetch, ZERO network,
  ZERO checkout, ZERO cache modification, ZERO execution of repository code.
- Reads ONLY the `pair_id` field from the prior 32-pair Holdout-2 audit key
  JSON to compute aggregate overlap counts; NEVER copies, logs, or exports
  prior keys, prior labels, or prior annotator information.
- ZERO hardcoded local paths; all external directories/files are supplied via
  CLI flags.

Usage example (from source/evidence/):
    python -X utf8 -B audit49_prepare.py \\
        --h1-pairs <path-to-p2a_holdout_pairs.csv> \\
        --h1-cache <path-to-h1-repos-dir> \\
        --h2-pairs <path-to-holdout2_pairs.csv> \\
        --h2-cache <path-to-h2-repos-cache-dir> \\
        --v8-key <path-to-v8_holdout2_blind_audit_key.json> \\
        --sanitized-out audit49_external_checks.csv \\
        --local-audit-dir ../../local_audit49

Offline self-test (from source/evidence/, no external paths required):
    python -X utf8 -B audit49_prepare.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess as sp
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

NAMESPACE_RATER_A = "audit49:rater_A"
NAMESPACE_RATER_B = "audit49:rater_B"
NAMESPACE_ADJ = "audit49:adjudication"
MIN_KEY_BYTES = 32
CONTEXT_LINES = 15
FIXED_EPOCH_UTC = 1767225600  # 2026-01-01T00:00:00Z

STRATUM_ORDER = [
    "tie_zero",
    "tie_pos",
    "opp_hist1_ux0",
    "opp_hist0_ux1",
    "agree_both1",
    "agree_both0",
]
SELECTED_STRATA = {"tie_zero", "tie_pos", "opp_hist1_ux0", "opp_hist0_ux1"}

RATER_BLANK_COLS = ["label", "rationale", "residual_cue_noted", "notes"]
ADJ_BLANK_COLS = [
    "rater_a_label_frozen",
    "rater_b_label_frozen",
    "disagreement_flag",
    "final_adjudicated_label",
    "adjudication_rationale",
    "adjudicator_id",
    "adjudication_date_utc",
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"(?:https?|ftp)://[^\s\"'<>)\]]+(?:\][^\s\"'<>)]*)?", re.I)
AT_AUTHOR_RE = re.compile(r"(@author\b).*$", re.I)
COPYRIGHT_RE = re.compile(r"\bCopyright\s*(?:\(c\)|©|\d{4}).*$", re.I)
LICENSE_RE = re.compile(r"\bLicensed\s+(?:under|to)\b.*$", re.I)
TRACKER_ID_RE = re.compile(
    r"\b(?:[A-Z]{2,12}-\d{2,6}|[Gg][Hh]-\d+|[Bb][Pp][Oo]-\d+|[Pp][Rr]\s*#?\d+)\b"
)
ISSUE_HASH_RE = re.compile(
    r"\b(issues?|bugs?|fix(?:es|ed)?|prs?|pull|tickets?|closes?|refs?|see)"
    r"\s+#\d{2,6}(?:\s*(?:,|and|&)\s*#\d{2,6})*\b",
    re.I,
)
COMMENT_FIX_NUM_RE = re.compile(
    r"\b(issues?|bugs?|fix(?:es|ed)?|prs?|tickets?)\s+\d{3,6}\b",
    re.I,
)
JAVA_PKG_RE = re.compile(r"^(\s*package\s+)([A-Za-z0-9_.]+)(;.*)$")
JAVA_IMPORT_RE = re.compile(
    r"^(\s*import\s+(?:static\s+)?)"
    r"((?:org\.apache|com\.google\.errorprone|io\.vertx|com\.puppycrawl|org\.codehaus\.groovy)"
    r"(?:\.[A-Za-z0-9_]+)*)"
    r"(\.[A-Za-z0-9_*]+;.*)$"
)
HUNK_HDR_RE = re.compile(r"^(@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)(.*)$")
SHA40_RE = re.compile(r"\b[0-9a-f]{40}\b", re.I)


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    env["LC_ALL"] = "C"
    return env


def run_git_bytes(
    repo: Path,
    args: list[str],
    stdin_bytes: bytes | None = None,
    timeout: int = 120,
) -> tuple[int, bytes, bytes]:
    cmd = [
        "git",
        "-c",
        "core.quotepath=false",
        "--no-optional-locks",
        "--no-lazy-fetch",
        "-C",
        str(repo),
        *args,
    ]
    proc = sp.run(
        cmd,
        input=stdin_bytes,
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        timeout=timeout,
        env=git_env(),
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_private_keys() -> dict[str, bytes]:
    """Generate three independent 256-bit CSPRNG private keys (one per role)."""
    keys = {
        "rater_A": secrets.token_bytes(MIN_KEY_BYTES),
        "rater_B": secrets.token_bytes(MIN_KEY_BYTES),
        "adjudication": secrets.token_bytes(MIN_KEY_BYTES),
    }
    if len(set(keys.values())) != 3:
        raise RuntimeError("CSPRNG collision across role keys; aborting.")
    return keys


def load_private_keys(
    keys_file: Path,
    ev_dir: Path,
    local_dir: Path | None = None,
) -> dict[str, bytes]:
    """Load and validate administrator-supplied local private keys JSON."""
    kf = keys_file.resolve()
    if not kf.is_file():
        raise FileNotFoundError(f"Private keys file not found: {kf}")
    if ev_dir in kf.parents or kf == ev_dir or ev_dir.parent in kf.parents:
        raise ValueError("Private keys file must NOT reside inside source/ or evidence/.")
    if local_dir is not None:
        ld = local_dir.resolve()
        for rdir in (ld / "rater_A", ld / "rater_B"):
            if rdir in kf.parents or kf == rdir:
                raise ValueError("Private keys file must NOT reside inside rater_A/ or rater_B/.")

    payload = json.loads(kf.read_text(encoding="utf-8"))
    raw_keys = payload.get("keys") if isinstance(payload, dict) else None
    if not isinstance(raw_keys, dict):
        raise ValueError("Invalid private keys JSON format: missing 'keys' object.")

    parsed: dict[str, bytes] = {}
    for role in ("rater_A", "rater_B", "adjudication"):
        val = raw_keys.get(role)
        if not isinstance(val, str):
            raise ValueError(f"Missing hex key for role '{role}'.")
        kb = bytes.fromhex(val.strip())
        if len(kb) < MIN_KEY_BYTES:
            raise ValueError(f"Key for role '{role}' shorter than {MIN_KEY_BYTES} bytes.")
        parsed[role] = kb

    if len(set(parsed.values())) != 3:
        raise ValueError("Role private keys must all be distinct.")
    return parsed


def save_private_keys(keys_path: Path, keys: dict[str, bytes]) -> None:
    """Persist private randomization keys strictly inside admin_restricted/."""
    payload = {
        "schema_version": "audit49_private_keys_v2",
        "warning": (
            "ADMIN RESTRICTED ONLY. Contains local CSPRNG private keys for HMAC-SHA256 "
            "item ordering. NEVER share with raters, NEVER print to terminal/logs/reports, "
            "and NEVER place inside source/ or any distribution archive."
        ),
        "algorithm": "HMAC-SHA256",
        "key_bits": MIN_KEY_BYTES * 8,
        "namespaces": {
            "rater_A": NAMESPACE_RATER_A,
            "rater_B": NAMESPACE_RATER_B,
            "adjudication": NAMESPACE_ADJ,
        },
        "keys": {
            "rater_A": keys["rater_A"].hex(),
            "rater_B": keys["rater_B"].hex(),
            "adjudication": keys["adjudication"].hex(),
        },
    }
    keys_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(keys_path, 0o600)
    except OSError:
        pass


def hmac_order_ids(pair_ids: list[str], key: bytes, namespace: str) -> list[str]:
    """Compute an independent HMAC-SHA256 keyed permutation of pair_ids."""
    if len(key) < MIN_KEY_BYTES:
        raise ValueError("HMAC key must be at least 256 bits.")
    scored = [
        (
            hmac.new(key, f"{namespace}|{pid}".encode("utf-8"), hashlib.sha256).hexdigest(),
            pid,
        )
        for pid in pair_ids
    ]
    digests = [d for d, _ in scored]
    assert len(set(digests)) == len(pair_ids), "Unexpected HMAC-SHA256 digest collision."
    scored.sort(key=lambda item: item[0])
    return [pid for _, pid in scored]


def assert_sheet_is_blank(sheet_path: Path, blank_cols: list[str]) -> None:
    """Verify an existing CSV has zero non-empty annotation/adjudication cells."""
    if not sheet_path.is_file():
        return
    df = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    for col in blank_cols:
        if col in df.columns and not (df[col].str.strip() == "").all():
            raise RuntimeError(
                f"REFUSING to overwrite non-blank human annotation/adjudication file: {sheet_path} "
                f"(non-empty values found in column '{col}')."
            )


def check_existing_local_dir(local_dir: Path, overwrite_existing: bool) -> None:
    """Protect existing keys, mappings, and annotation sheets from accidental overwrite."""
    # Hard safety guard: NEVER overwrite non-blank human labels even with --overwrite-existing
    assert_sheet_is_blank(local_dir / "rater_A" / "rater_A_annotations.csv", RATER_BLANK_COLS)
    assert_sheet_is_blank(local_dir / "rater_B" / "rater_B_annotations.csv", RATER_BLANK_COLS)
    assert_sheet_is_blank(local_dir / "admin_restricted" / "adjudication_sheet.csv", ADJ_BLANK_COLS)

    protected_paths = [
        local_dir / "MANUAL_ZH.md",
        local_dir / "admin_restricted" / "private_randomization_keys.json",
        local_dir / "admin_restricted" / "admin_key_mapping.csv",
        local_dir / "admin_restricted" / "admin_key_mapping.json",
        local_dir / "admin_restricted" / "adjudication_sheet.csv",
        local_dir / "admin_restricted" / "local_build_manifest.json",
        local_dir / "rater_A" / "rater_A_annotations.csv",
        local_dir / "rater_B" / "rater_B_annotations.csv",
    ]
    existing = [p for p in protected_paths if p.exists()]
    for case_dir in (local_dir / "rater_A" / "cases", local_dir / "rater_B" / "cases"):
        if case_dir.is_dir() and any(case_dir.glob("*.txt")):
            existing.append(case_dir)

    if existing and not overwrite_existing:
        listed = ", ".join(str(p.relative_to(local_dir)) for p in existing[:6])
        raise FileExistsError(
            f"Refusing to overwrite existing local audit artifacts in {local_dir} ({listed}). "
            "By default existing keys, mappings, sheets, and cases are never overwritten. "
            "Write to a fresh --local-audit-dir, or pass --overwrite-existing (with optional "
            "--keys-file for explicit deterministic local rebuild; non-blank sheets are always protected)."
        )


def classify_stratum(cb: int, cc: int, hist: float, ux: float) -> str:
    if cb == cc:
        assert hist == 0.5, f"Expected hist==0.5 on tie cb={cb}, cc={cc}, got {hist}"
        return "tie_zero" if cb == 0 else "tie_pos"
    if cb > cc:
        assert hist == 1.0, f"Expected hist==1.0 on cb={cb}>cc={cc}, got {hist}"
        assert ux in (0.0, 1.0)
        return "opp_hist1_ux0" if ux == 0.0 else "agree_both1"
    assert cb < cc and hist == 0.0
    assert ux in (0.0, 1.0)
    return "opp_hist0_ux1" if ux == 1.0 else "agree_both0"


def load_locked_master(ev: Path) -> pd.DataFrame:
    """Deterministically reconstruct the 240-row master table & 119-pair census.

    Completely independent of any private randomization key.
    """
    h1 = pd.read_csv(
        ev / "src/v17_3_en/data/primary_5seed_gelu_holdout8_pairs.csv",
        float_precision="round_trip",
    )
    h2 = pd.read_csv(
        ev / "src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv",
        float_precision="round_trip",
    )
    h1["cohort"] = "H1"
    h2["cohort"] = "H2"
    w = pd.concat([h1, h2], ignore_index=True)
    assert len(h1) == 80 and len(h2) == 160 and len(w) == 240
    assert w["pair_id"].is_unique

    # Cross-validate against bundled history39_pairs.csv and phase3 tables
    h39 = pd.read_csv(ev / "history39_pairs.csv", float_precision="round_trip").set_index("pair_id")
    astra = pd.read_csv(
        ev / "inputs/phase3/pair_scores_pooled24_astra.csv",
        float_precision="round_trip",
    ).set_index("pair_id")
    claude = pd.read_csv(
        ev / "inputs/phase3/pair_scores_pooled24_claude.csv",
        float_precision="round_trip",
    ).set_index("pair_id")

    idx = w["pair_id"]
    h39 = h39.loc[idx].reset_index()
    astra = astra.loc[idx].reset_index()
    claude = claude.loc[idx].reset_index()

    assert (w["repo"] == h39["repo"]).all(), "repo mismatch vs history39_pairs.csv"
    assert (w["cohort"] == h39["cohort"]).all(), "cohort mismatch vs history39_pairs.csv"
    assert (w["cb"] == h39["locked_cb"]).all(), "cb mismatch vs history39_pairs.csv"
    assert (w["cc"] == h39["locked_cc"]).all(), "cc mismatch vs history39_pairs.csv"
    assert (w["hist"] == h39["locked_hist"]).all(), "hist mismatch vs history39_pairs.csv"

    for name, ph3 in [("astra", astra), ("claude", claude)]:
        assert (w["repo"] == ph3["repo"]).all(), f"repo mismatch vs phase3 {name}"
        assert (w["cb"] == ph3["cb"]).all(), f"cb mismatch vs phase3 {name}"
        assert (w["cc"] == ph3["cc"]).all(), f"cc mismatch vs phase3 {name}"
        assert (w["hist"] == ph3["hist"]).all(), f"hist mismatch vs phase3 {name}"
        assert (w["linear_base"] == ph3["linear_base"]).all(), f"linear_base mismatch vs phase3 {name}"
    assert (astra["language"].str.lower() == claude["language"].str.lower()).all()

    w["language"] = astra["language"].str.lower()
    w["stratum"] = [
        classify_stratum(int(r.cb), int(r.cc), float(r.hist), float(r.linear_base))
        for r in w.itertuples(index=False)
    ]
    w["selected"] = w["stratum"].isin(SELECTED_STRATA).astype(int)
    w["inclusion_prob"] = w["selected"].astype(float)
    assert int(w["selected"].sum()) == 119
    assert int((w["selected"] == 0).sum()) == 121
    return w


def read_v8_pair_ids_only(v8_key_path: Path | None) -> tuple[bool, set[str]]:
    """Read ONLY the `pair_id` field from v8_holdout2_blind_audit_key.json.

    Never inspects, stores, logs, or exports keys, labels, or annotator fields.
    """
    if v8_key_path is None or not v8_key_path.is_file():
        return False, set()
    raw = json.loads(v8_key_path.read_text(encoding="utf-8-sig"))
    pids: set[str] = set()
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and "pair_id" in entry:
                pids.add(str(entry["pair_id"]).strip())
    elif isinstance(raw, dict):
        for val in raw.values():
            if isinstance(val, dict) and "pair_id" in val:
                pids.add(str(val["pair_id"]).strip())
            elif isinstance(val, list):
                for entry in val:
                    if isinstance(entry, dict) and "pair_id" in entry:
                        pids.add(str(entry["pair_id"]).strip())
    return True, pids


def redact_diff_body(
    raw_diff: str,
    repo_slug: str,
    buggy_path: str,
    clean_path: str,
    commit_sha: str,
    parent_sha: str,
    language: str,
) -> tuple[str, dict[str, int]]:
    """Redact metadata, paths, emails, URLs, issue IDs, licenses, and repo headers."""
    ext = "java" if language == "java" else "py"
    org, proj = repo_slug.split("__", 1) if "__" in repo_slug else ("", repo_slug)
    slug_variants = sorted(
        {
            s
            for s in [
                repo_slug,
                f"{org}/{proj}" if org else proj,
                buggy_path,
                buggy_path.replace("/", "\\"),
                clean_path,
                clean_path.replace("/", "\\"),
                commit_sha,
                parent_sha,
                commit_sha[:10],
                parent_sha[:10],
            ]
            if s and len(s) >= 6
        },
        key=len,
        reverse=True,
    )
    # Repo/org tokens masked on comment/header/issue lines so executable code stays readable
    org_proj_tokens = sorted(
        {t for t in [org, proj, proj.replace("-", "_"), proj.replace("-", "")] if t and len(t) >= 4},
        key=len,
        reverse=True,
    )
    comment_repo_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(t) for t in org_proj_tokens) + r")\b", re.I)
        if org_proj_tokens
        else None
    )

    counts = {
        "headers_stripped": 0,
        "emails": 0,
        "urls": 0,
        "authors": 0,
        "copyrights": 0,
        "licenses": 0,
        "issues": 0,
        "packages_or_imports": 0,
        "paths_or_shas": 0,
        "comment_repo_tokens": 0,
    }

    out_lines: list[str] = [
        f"--- a/[REDACTED_TARGET_FILE.{ext}]",
        f"+++ b/[REDACTED_TARGET_FILE.{ext}]",
    ]
    hunks = 0
    added = 0
    deleted = 0

    for line in raw_diff.splitlines():
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ", "old mode ", "new mode ")):
            counts["headers_stripped"] += 1
            continue

        if line.startswith("@@ "):
            hunks += 1
            m_hk = HUNK_HDR_RE.match(line)
            if m_hk:
                hk_head, hk_tail = m_hk.group(1), m_hk.group(2)
                tail_s = hk_tail.strip()
                if tail_s.startswith(("package ", "import ")) or (
                    language == "java" and ("package " in tail_s or "import " in tail_s)
                ):
                    counts["packages_or_imports"] += 1
                    out_lines.append(f"{hk_head} [REDACTED_HEADER_CONTEXT]")
                    continue
                prefix = hk_head
                content = hk_tail
            else:
                prefix = ""
                content = line
        elif line.startswith(("+", "-", " ")):
            prefix = line[0]
            content = line[1:]
            if prefix == "+":
                added += 1
            elif prefix == "-":
                deleted += 1
        else:
            prefix = ""
            content = line

        # Exact literal path/slug/SHA masking
        for lit in slug_variants:
            if lit in content:
                content = content.replace(lit, "[REDACTED_ID]")
                counts["paths_or_shas"] += 1

        # 40-hex SHAs anywhere
        content, n_sha = SHA40_RE.subn("[REDACTED_SHA]", content)
        counts["paths_or_shas"] += n_sha

        # Emails, URLs, @author, Copyright, Issue/PR IDs
        content, n_em = EMAIL_RE.subn("[REDACTED_EMAIL]", content)
        counts["emails"] += n_em

        content, n_url = URL_RE.subn("[REDACTED_URL]", content)
        counts["urls"] += n_url

        content, n_auth = AT_AUTHOR_RE.subn(r"\1 [REDACTED_AUTHOR]", content)
        counts["authors"] += n_auth

        content, n_cp = COPYRIGHT_RE.subn("[REDACTED_COPYRIGHT]", content)
        counts["copyrights"] += n_cp

        content, n_tr = TRACKER_ID_RE.subn("[REDACTED_ISSUE_REF]", content)
        counts["issues"] += n_tr

        content, n_ih = ISSUE_HASH_RE.subn(r"\1 [REDACTED_ISSUE_REF]", content)
        counts["issues"] += n_ih

        # Java package & known org/repo import prefixes
        if language == "java":
            m_pkg = JAVA_PKG_RE.match(content)
            if m_pkg:
                content = f"{m_pkg.group(1)}[REDACTED_PACKAGE]{m_pkg.group(3)}"
                counts["packages_or_imports"] += 1
            else:
                m_imp = JAVA_IMPORT_RE.match(content)
                if m_imp:
                    content = f"{m_imp.group(1)}[REDACTED_PKG]{m_imp.group(3)}"
                    counts["packages_or_imports"] += 1

        # Comment/license/prose-issue redactions (leaving executable code intact)
        stripped = content.lstrip()
        is_comment = stripped.startswith(("//", "/*", "*", "#", '"""', "'''"))
        if is_comment:
            content, n_lic = LICENSE_RE.subn("[REDACTED_LICENSE]", content)
            counts["licenses"] += n_lic
            content, n_cf = COMMENT_FIX_NUM_RE.subn(r"\1 [REDACTED_ISSUE_REF]", content)
            counts["issues"] += n_cf
        if comment_repo_re is not None and (is_comment or "[REDACTED_ISSUE_REF]" in content):
            content, n_rt = comment_repo_re.subn("[REDACTED_REPO]", content)
            counts["comment_repo_tokens"] += n_rt

        out_lines.append(prefix + content)

    stats = {
        "hunks": hunks,
        "added": added,
        "deleted": deleted,
        "total_lines": len(out_lines),
        "redaction_total": sum(counts.values()),
        **counts,
    }
    return "\n".join(out_lines) + "\n", stats


def build_rater_manual_zh(rater_label: str, prefix: str, csv_name: str) -> str:
    """Build a strictly self-contained Chinese rater manual.

    Contains COMPLETE category definitions and operating instructions, with ZERO
    references to parent directories, strata, models, history counts, prior
    audits, keys, or any other rater.
    """
    return f"""# 独立人工核查操作与标注指南（{rater_label}）

> **重要声明（严格人工独立核查 / 禁止使用 AI 替代）**
> 本指南供您（{rater_label}）独立完成 119 条代码差异样本的候选修复真实性核查。
> 本次任务**严禁**使用 AI 工具生成标签或替代人工判断；您的标注表 `{csv_name}` 在分发前保持完全空白。

---

## 1. 核查任务与范围边界

1. **唯一判定问题**：仅依据 `cases/{prefix}_001.txt` 至 `cases/{prefix}_119.txt` 中给出的单个目标文件“父提交至候选提交”的脱敏文本差异（unified diff，含上下 15 行上下文），判断**该次提交对当前目标文件的修改是否实际涉及功能性缺陷修复**。
2. **仅审当前目标文件的修改，不能推断未触及文件无缺陷**：
   - 本批材料仅展示该次提交修改过的目标文件片段，不包含仓库中的其他文件。
   - 即使某条样本被判定为 `clear_fix`（明确修复），也**不能**据此认证同一仓库中未被该提交触及的其他文件没有缺陷。

---

## 2. 安全处理与盲法说明

1. **作为不可信纯文本阅读**：所有 `.txt` 文件均来自第三方开源代码库的历史文本差异片段，**严禁编译、解释、运行或粘贴执行其中任何代码**。
2. **已遮盖的元数据**：
   - 已移除或脱敏：提交说明（commit message）、作者姓名与邮箱、提交时间、提交与对象哈希、仓库名与真实文件路径、`package` 路径、部分组织级 `import` 前缀、URL、邮箱、`@author`、版权/许可声明及常见 Issue/PR 编号，以及外部研究元数据。
3. **不宣称“双盲”或“对代码内容完全盲”**：
   - 为保留代码逻辑的可读性，可执行代码中的函数名、类名、领域 API 与局部变量未作破坏性重命名，因此代码内容本身仍可能保留可辨认的项目或领域线索。
   - **本核查不因元数据和编号保密而宣称“双盲”，也不宣称对代码内容完全盲。** 若您在阅读某条样本时辨认出具体项目、框架或仓库线索，请在 `{csv_name}` 的 `residual_cue_noted` 列如实填 `1`（未辨认填 `0`），以便后续透明汇报盲法局限。
4. **严格独立完成**：
   - 请全程独立审阅并完成全部 119 条样本，**不得与他人交流讨论样本内容或判定结果，不得使用搜索引擎、代码检索工具或 Git 历史查询原仓库与原始提交**。

---

## 3. 五类标注体系与判定标准

每条样本必须在 `label` 列填写以下 **5 个互斥类别之一**（严格使用英文代码值，区分大小写），并在 `rationale` 列用简明中文或英文写明依据（建议 1–2 句话指出观察到的具体代码修改点及归类理由）：

| 类别代码 (`label`) | 中文名称 | 判定标准与典型特征 |
| :--- | :--- | :--- |
| `clear_fix` | **明确修复** | diff 明确修正了目标文件中的功能性缺陷或错误运行行为。典型特征：修复空指针/越界/除零/溢出/类型错误/资源泄漏/并发竞态/状态机错误/条件判断反了/遗漏边界检查/错误异常处理/错误返回值或计算逻辑错误，且没有混入大幅无关改动。 |
| `functional_change` | **功能变更** | 属于非缺陷性的功能新增、行为变更、特性扩展、配置/参数/API 扩展或性能优化，且从 diff 本身看并无证据表明原逻辑存在缺陷（例如新增可选参数、支持新格式/新分支、调整默认策略但原行为亦合理）。 |
| `non_functional` | **非功能修改** | 不改变程序预期功能行为的维护性修改。典型特征：纯重构/提取方法/重命名、代码格式化/lint/风格调整、注释/Javadoc/docstring 增删改、无运行时影响的类型注解、日志或报错文案微调、清理未使用的导入/变量/死代码、纯构建/测试辅助调整。 |
| `mixed` | **混合修改** | 同一个目标文件的 diff 中**同时包含**明确的功能性缺陷修复**以及**相当规模的无关功能变更或非功能重构/清理，无法将其整体归为单一的“明确修复”或“非功能/功能变更”。 |
| `insufficient_evidence` | **证据不足** | 仅凭当前隔离的目标文件脱敏 diff 与上下 15 行上下文**无法可靠判断**其究竟是缺陷修复、刻意功能变更还是非功能重构（例如修改了某个常量/标志位/调用参数，但脱离缺失的调用方、规范文档或跨文件改动无法判断原值是否有误）。注：若某条样本的 `evidence_status` 标明证据不可得，同样填 `insufficient_evidence` 并注明“证据不可得”。 |

### 关键边界判定原则
- **宁缺毋滥，禁止猜测**：无法从给定 diff 确定原行为是否“有错”时，应选 `insufficient_evidence`，切勿因为“可能是在修 bug”而强行归为 `clear_fix`。
- **防御性检查 vs. 缺陷修复**：若新增的 `null`/边界/异常保护明显修补了一个会直接崩溃或产生错误结果的漏洞，倾向 `clear_fix`；若只是对外部契约之外的通用健壮性增强且无明显故障路径，需结合上下文审慎区分 `functional_change` 或 `insufficient_evidence`。
- **微小顺带清理不自动升级为 `mixed`**：若主体是明确缺陷修复，仅顺手删掉 1–2 行相关空行或无用导入，仍归 `clear_fix`；只有当无关功能变更或成片重构/格式化与缺陷修复并存且占显著比例时，才归为 `mixed`。
- **切勿借助外部信息**：即使代码中出现熟悉 API，也严禁搜索原仓库、Issue 或提交日志来“补全”上下文。

---

## 4. 空白表填写与提交说明

请直接在本目录中的 `{csv_name}` 填写结果。除以下允许填写的空白列外，**不得修改预设只读列、不得增删行、不得重排样本顺序**：

- `rater_item_id`（预设只读）：匿名样本编号（`{prefix}_001`–`{prefix}_119`），与 `cases/{prefix}_XXX.txt` 一一对应。
- `language`（预设只读）：目标文件语言（`java` 或 `python`）。
- `evidence_status`（预设只读）：证据可用状态（`available` 或不可得原因）。
- `label`（**必填**）：五选一：`clear_fix` / `functional_change` / `non_functional` / `mixed` / `insufficient_evidence`。
- `rationale`（**必填**）：简明判定理由（说明观察到的具体代码改动及归类依据）。
- `residual_cue_noted`（**必填**）：是否在代码中辨认出具体项目或仓库线索（`0` = 否，`1` = 是）。
- `notes`（选填）：补充说明（如上下文缺失位置、不确定点等）。

### 提交与冻结流程
1. 请按 `cases/{prefix}_001.txt` 至 `cases/{prefix}_119.txt` 逐条审阅并在 `{csv_name}` 中填写对应行。
2. 全部 119 行填写并自查无遗漏、无拼写错误后，请将 `{csv_name}` 单独交回管理员。
3. 管理员收到后将立即计算并记录该文件的 SHA-256 哈希与 UTC 冻结时间戳作为不可更改的原始独立记录；提交后请勿再修改该文件。
"""


def build_rater_readme_zh(rater_label: str, prefix: str, csv_name: str, manual_name: str) -> str:
    """Build a strictly self-contained rater README with ZERO upward references."""
    return f"""# 独立阅卷包说明（{rater_label}）

本目录为发给 **{rater_label}** 的完全自足独立阅卷包，包含全部所需说明、样本与空白表（无需且请勿访问本目录之外的任何文件）。

## 目录内容
1. `{manual_name}`：完整中文标注类别定义、边界判定原则、安全纪律与填表操作指南（**请先完整阅读**）。
2. `cases/{prefix}_001.txt` 至 `cases/{prefix}_119.txt`：119 份已脱敏的目标文件文本 diff（仅作为不可信纯文本阅读，**严禁编译或执行任何代码**）。
3. `{csv_name}`：您的独立空白标注表（共 119 行，所有标注列均为空白）。

## 简要操作步骤
1. 先通读本目录内的 `{manual_name}`，确认五类标签定义与边界原则。
2. 逐条审阅 `cases/{prefix}_001.txt` 至 `cases/{prefix}_119.txt`，在 `{csv_name}` 中填写 `label`、`rationale`、`residual_cue_noted`（以及可选的 `notes`）。
3. 全程独立完成，切勿与他人讨论样本内容，切勿搜索外部代码库、Issue 或提交历史。
4. 注意：代码标识符本身仍可能残留可辨认线索，本核查不宣称双盲；若辨认出项目线索，请在 `residual_cue_noted` 如实填 `1`。
5. 全部 119 行填写完毕后，请勿改动预设列或行序，将 `{csv_name}` 单独交回管理员进行 SHA-256 独立冻结。
"""


def build_admin_manual_zh() -> str:
    """Build the full administrator-only protocol manual (contains strata & model info)."""
    return """# 管理员完整核查方案与规程手册（ADMIN ONLY — 严禁分发给阅卷人）

> **严格隔离与分发警告**
> 本手册包含样本分层、模型对照（UniXcoder `linear_base` 与 12 个月历史提交数）、纳入概率、旧 32 例重合以及裁决/密钥管理信息，**仅限管理员保管，严禁发送给 Rater A 或 Rater B，严禁打包进入 `source/` 或任何匿名分发压缩包**。
> 两位阅卷人各自目录内已配备完全自足的中文操作指南（`rater_A/MANUAL_RATER_A_ZH.md`、`rater_B/MANUAL_RATER_B_ZH.md`），不含任何分层、模型或另一位阅卷人信息。

---

## 1. 核查目标、样本普查分层与非外推边界

1. **唯一核查问题**：仅依据给定目标文件的“父提交至候选提交”的脱敏文本差异（unified diff，含上下 15 行上下文），判断**该次提交对当前目标文件的修改是否实际涉及功能性缺陷修复**。
2. **仅审候选修复，无法认证对照文件无缺陷**：
   - 阅卷材料中**不包含**未触及的对照文件（control file）。
   - 即使某条样本被判定为 `clear_fix`（明确修复），也**不能**据此认证同一配对中未被该提交触及的对照文件没有缺陷。
3. **119/240 普查分层与严格非外推边界**：
   - 主表严格取包内冻结的 240 行现代样本（Holdout-1 80 行 + Holdout-2 160 行），仅依据锁定的 `cb`、`cc`、`hist` 与 UniXcoder `linear_base` 划分 6 个互斥分层，与私有随机化密钥完全独立：
     - **纳入普查（纳入概率 = 1.0，共 119 例）**：
       1. `tie_zero`（`cb == cc == 0`, `hist == 0.5`）：12 例
       2. `tie_pos`（`cb == cc > 0`, `hist == 0.5`）：27 例（历史平局合计 39 例）
       3. `opp_hist1_ux0`（`cb > cc`, `linear_base == 0`）：43 例
       4. `opp_hist0_ux1`（`cb < cc`, `linear_base == 1`）：37 例（历史与 UniXcoder 严格反向合计 80 例）
     - **未抽样一致层（纳入概率 = 0.0，共 121 例，不抽样）**：
       5. `agree_both1`（`cb > cc`, `linear_base == 1`）：92 例
       6. `agree_both0`（`cb < cc`, `linear_base == 0`）：29 例
   - 覆盖全部 24 个仓库（每仓 2–8 例；Holdout-1 30/80，Holdout-2 89/160；Java 66/120，Python 53/120）。
   - **非外推边界**：因为 121 例一致样本纳入概率为 0，本批核查结果**仅描述上述 119 例特定分层，严禁外推至全部 240 例总体或外部代码库**。
4. **与旧 32 例 Holdout-2 盲审完全分离**：
   - 仅通过只读原键文件的 `pair_id` 字段核实总体聚合重合（13/119 落入普查层，19/121 落入未抽样层，合计 32/240）。
   - 本轮双人核查不复制、不输出、不参考任何旧密钥、旧标签或旧标注人信息；历史 32 例审计的局限（仅存共识标签、模板暴露修复侧/对照侧、非代表性切片）保持不变。
5. **严禁使用旧版固定种子阅卷包**：
   - 此前 v49 使用公开固定种子生成的旧表从未发放、无人作答，但因固定种子与冻结样本 ID 可公开反推映射，**绝对不可用于正式核查**。本轮使用本地私有随机密钥生成的 `local_audit49/` 为唯一候选阅卷包。

---

## 2. 私有随机化、密钥隔离、时间戳防泄漏与非双盲声明

1. **本地安全随机密钥与 HMAC-SHA256 独立命名空间**：
   - 为 Rater A、Rater B、裁决表分别调用本地加密安全随机源（`secrets.token_bytes(32)`）生成 3 个彼此独立的 256 位私有随机密钥，仅保存在 `admin_restricted/private_randomization_keys.json`。
   - 各自在其独立命名空间（`audit49:rater_A`、`audit49:rater_B`、`audit49:adjudication`）下以 HMAC-SHA256 生成彼此独立的样本顺序与匿名编号（`RA_001`–`RA_119`、`RB_001`–`RB_119`、`ADJ_001`–`ADJ_119`）。
   - 密钥绝不写入脚本、分发包、README、终端日志、报告、`local_build_manifest.json` 或阅卷人目录；不记录每例证据指纹。
2. **默认禁覆盖与显式本地重建**：
   - 默认情况下，若目标目录已存在任何密钥、映射、清单、空白表或案例文件，构建脚本拒绝覆盖并中止。
   - 管理员如需本地复建同一映射，须显式传入 `--keys-file <private_randomization_keys.json>`（写至新目录，或额外显式加 `--overwrite-existing`）；即便传入 `--overwrite-existing`，只要任何标注/裁决表存在非空单元格，脚本仍无条件拒绝覆盖。
   - 公开统计与样本选择（`audit49_prepare.py --sanitized-only` 与纯离线 `audit49.py`）完全独立于私有随机化密钥。
3. **文件写出顺序与时间戳防泄漏**：
   - 案例文件严格按匿名顺序（`RA_001`→`RA_119`、`RB_001`→`RB_119`）直接写出（绝不按原 `pair_id` 遍历写出再改名），且两个阅卷目录内所有文件的 `atime`/`mtime` 均统一归零为固定 UTC 时间戳（`2026-01-01T00:00:00Z`），防止文件系统顺序或时间戳暴露原样本顺序。
4. **独立发放与不宣称“双盲”**：
   - `rater_A/` 仅供单独发给 Rater A，`rater_B/` 仅供单独发给 Rater B；管理员另行严格保管 `admin_restricted/` 及其中的私有密钥与映射表。
   - **不得依据密钥保密性宣称“双盲”**：可执行代码中的函数名、类名、领域 API 与习惯写法仍可能被阅卷人辨认，因此仅属元数据盲化（metadata-blinded）独立双人核查，并在表中记录 `residual_cue_noted` 以便透明报告。

---

## 3. 五类标注体系与判定标准（与阅卷人手册完全一致）

| 类别代码 (`label`) | 中文名称 | 判定标准摘要 |
| :--- | :--- | :--- |
| `clear_fix` | **明确修复** | 明确修正目标文件中的功能性缺陷或错误运行行为，无大幅无关改动。 |
| `functional_change` | **功能变更** | 非缺陷性的功能新增、行为变更、特性/API 扩展或性能优化，无证据表明原逻辑有错。 |
| `non_functional` | **非功能修改** | 不改变预期功能行为的维护性修改（重构、格式、注释、无运行时影响类型注解、文案/死代码清理等）。 |
| `mixed` | **混合修改** | 同一目标文件 diff 同时包含明确功能缺陷修复与相当规模的无关功能变更或非功能重构。 |
| `insufficient_evidence` | **证据不足** | 仅凭隔离的目标文件脱敏 diff 与上下 15 行上下文无法可靠判定（或本地证据不可得）。 |

---

## 4. 独立冻结、分歧裁决与一致率统计规程

1. **独立冻结（Independent Freeze）**：
   - 两位阅卷人分别独立完成全部 119 行填写并单独交回各自 CSV（`rater_A_annotations.csv`、`rater_B_annotations.csv`）。
   - 管理员在**任何比对、解盲或讨论之前**，立即计算并记录两份原始 CSV 的 SHA-256 哈希与 UTC 冻结时间戳，并将原始文件设为只读存档，绝不回改。
2. **分歧裁决（Disagreement Adjudication）**：
   - 仅在双人原始表均冻结后，管理员依据 `admin_restricted/admin_key_mapping.csv` 将 `RA_*` 与 `RB_*` 对齐到裁决编号 `ADJ_001`–`ADJ_119`，并将双方冻结原始标签原样填入 `admin_restricted/adjudication_sheet.csv`。
   - 对双方 `label` 不一致的条目，由独立第三位裁决人（或带完整书面记录的复核共识流程）依据同一脱敏 diff 作出最终裁决，填写 `final_adjudicated_label`、`adjudication_rationale`、`adjudicator_id` 和 `adjudication_date_utc`。
3. **一致率与 Kappa 退化处理**：
   - **主口径（全量 119 例，不剔除无法判断项）**：报告五类原始一致率（observed agreement $p_o$）、完整 $5 \times 5$ 混淆矩阵、双人边际分布、各类别特异一致率（specific agreement）以及非加权 Cohen's $\kappa$。
   - **Kappa 退化保护**：当偶然一致期望 $p_e = 1$（即 $1 - p_e = 0$，导致 $\kappa = 0/0$ 无定义）时，**必须明确标注 $\kappa$ 为 `undefined_degenerate`**，绝不强行填 0 或 1；当 $p_e > 0.85$ 引发高流行率悖论时，须显式加注 `prevalence_degenerate_caution`，并**同步报告 $p_o$、完整 $5 \times 5$ 矩阵、类别边际分布及 Gwet's $AC_1$**。
4. **“无法判断（`insufficient_evidence`）”处理规则**：
   - **主报告严禁静默剔除 `insufficient_evidence`**：须明确报告每位阅卷人的 `insufficient_evidence` 数量、双方共同判为 `insufficient_evidence` 的数量及单方判为 `insufficient_evidence` 的数量，并将其保留为 119 例主分母中的第 5 类。
   - **次级敏感性**：可额外报告“仅限双方均给出明确四类判断（1–4）”子集上的一致率与 $\kappa$/$AC_1$，但必须同屏给出被排除样本数及其分层分布，且不得取代 119 例主口径。
"""


def build_admin_readme_zh() -> str:
    return """# 管理员隔离目录说明（ADMIN ONLY — 严禁分发给阅卷人）

> **严格隔离警告**：本目录包含本地私有随机密钥、匿名编号到原始 `pair_id`、仓库、提交 SHA、文件路径、锁定得分与分层的完整映射以及含分层说明的管理员手册。**严禁向 Rater A 或 Rater B 暴露，严禁将密钥打印至终端/日志/报告，也严禁打包进匿名分发压缩包（`source/` 或 `SizeControlled_CPDP_v50_source.zip`）**。

## 目录内容
- `MANUAL_ADMIN_ZH.md`：完整管理员方案手册（含 119/240 分层、UniXcoder/历史对照、旧 32 例重合、密钥隔离、裁决与 $\\kappa$ 退化统计规程）。
- `private_randomization_keys.json`：三组独立的本地 CSPRNG 256 位私有随机密钥（用于 `audit49:rater_A`、`audit49:rater_B`、`audit49:adjudication` 命名空间下的 HMAC-SHA256 排序）。**仅供管理员单独安全保管**，用于必要时通过 `--keys-file` 显式本地复建。
- `admin_key_mapping.csv` / `admin_key_mapping.json`：119 条样本的完整管理员映射（`ADJ_*` <-> `RA_*` <-> `RB_*` <-> `pair_id` / `cohort` / `repo` / `language` / `stratum` / `commit_sha` / `parent_sha` / `buggy_path` / `clean_path` / 证据状态与脱敏统计）。**不含私钥、不含每例文件哈希、不含旧 32 例盲审的密钥/标签/标注人信息。**
- `adjudication_sheet.csv`：空白裁决表（共 119 行，所有双人冻结标签与最终裁决列均为空白）。
- `local_build_manifest.json`：生成时的结构、空白表校验与手册/表格 SHA-256 记录（**不含任何私钥值、旧固定种子或每例证据指纹**）。

## 管理员操作流程
1. **单独分发（不发送本目录）**：
   - 仅将 `../rater_A/` 整个目录单独发给 Rater A（目录内已自带 `README_RATER_A_ZH.md`、`MANUAL_RATER_A_ZH.md`、`cases/RA_*.txt` 和空白 `rater_A_annotations.csv`，完全自足，无任何向上引用）。
   - 仅将 `../rater_B/` 整个目录单独发给 Rater B（目录内已自带 `README_RATER_B_ZH.md`、`MANUAL_RATER_B_ZH.md`、`cases/RB_*.txt` 和空白 `rater_B_annotations.csv`，完全自足，无任何向上引用）。
   - **禁止宣称双盲**：代码标识符仍可能被辨认，仅属元数据盲化独立双人核查。
   - **禁止使用 v49 旧固定种子表**：本轮 `local_audit49/` 是唯一候选阅卷包。
2. **保护已有映射与标注**：默认运行 `audit49_prepare.py` 不会覆盖任何已存在的密钥/映射/标注文件；如需本地显式复建，请使用 `--keys-file` 指向本目录的 `private_randomization_keys.json` 并输出至空目录。
3. **独立冻结**：收到两份已填完的 CSV 后，在比对或解盲前立即记录各自 SHA-256 哈希与 UTC 冻结时间，并将原始文件设为只读存档。
4. **分歧裁决与统计报告**：严格依据 `MANUAL_ADMIN_ZH.md` 与 `audit49_protocol.txt` 完成 `adjudication_sheet.csv` 裁决及全量 119 例 $p_o$、$5\\times 5$ 混淆矩阵、Cohen's $\\kappa$（含退化检测与 Gwet's $AC_1$）及 `insufficient_evidence` 主/次口径报告。
"""


def audit_rater_directory(
    rater_dir: Path,
    own_prefix: str,
    other_prefix: str,
    other_rater_label: str,
    private_keys: dict[str, bytes],
    expected_case_count: int = 119,
) -> None:
    """Strict post-build leakage, self-containment, and timestamp audit on a rater folder."""
    forbidden_common = [
        "../",
        "..\\",
        "MANUAL_ZH.md",
        "MANUAL_ADMIN_ZH",
        "README_ADMIN_ZH",
        "admin_restricted",
        "admin_key_mapping",
        "adjudication_sheet",
        "private_randomization_keys",
        "local_build_manifest",
        "ADJ_",
        "UniXcoder",
        "linear_base",
        "Holdout-1",
        "Holdout-2",
        "tie_zero",
        "tie_pos",
        "opp_hist",
        "agree_both",
        "pair_id",
        "39 例",
        "80 例",
        "121 例",
        "240 例",
        "32 例",
        "历史平局",
        "严格反向",
        "纳入概率",
        "对照文件",
        "control file",
        "history counts",
        "model scores",
        "双盲",
        "double-blind",
        "_order_seed",
        other_prefix + "_",
        other_rater_label,
        other_rater_label.replace(" ", "_").lower(),
    ]
    # Also forbid any 16-hex slice of any private key
    key_slices: list[str] = []
    for kb in private_keys.values():
        hx = kb.hex()
        key_slices.extend([hx, hx[:16], hx[16:32], hx[32:48], hx[48:64]])

    # Audit docs and CSV
    for fpath in sorted(rater_dir.glob("*")):
        if not fpath.is_file():
            continue
        txt = fpath.read_text(encoding="utf-8-sig")
        for tok in forbidden_common:
            if tok == "双盲":
                cleaned = re.sub(r"不[^。\n]{0,16}宣称“?双盲”?", "", txt)
                if "双盲" in cleaned:
                    raise AssertionError(f"Unqualified '双盲' in {fpath}")
                continue
            if tok == "double-blind":
                cleaned = re.sub(r"NOT claim [^.\n]*double-blind(?:ing)?", "", txt, flags=re.I)
                if "double-blind" in cleaned.lower():
                    raise AssertionError(f"Unqualified 'double-blind' in {fpath}")
                continue
            if tok in txt:
                raise AssertionError(f"Forbidden token {tok!r} leaked into {fpath}")
        for ks in key_slices:
            if ks in txt:
                raise AssertionError(f"Private key material leaked into {fpath}")
        st = fpath.stat()
        if int(st.st_mtime) != FIXED_EPOCH_UTC:
            raise AssertionError(f"Non-normalized mtime on {fpath}: {st.st_mtime}")

    # Audit all case files
    cases = sorted((rater_dir / "cases").glob(f"{own_prefix}_*.txt"))
    assert len(cases) == expected_case_count, f"Expected {expected_case_count} cases in {rater_dir}, got {len(cases)}"
    for cpath in cases:
        txt = cpath.read_text(encoding="utf-8")
        hdr = txt.split("=" * 80, 1)[0] if "=" * 80 in txt else txt
        st = cpath.stat()
        if int(st.st_mtime) != FIXED_EPOCH_UTC:
            raise AssertionError(f"Non-normalized mtime on {cpath}: {st.st_mtime}")
        if "../" in hdr or "..\\" in hdr:
            raise AssertionError(f"Upward path reference in case header {cpath}")
        if "admin_restricted" in txt or "UniXcoder" in txt or "MANUAL_ZH.md" in txt:
            raise AssertionError(f"Metadata leak in case file {cpath}")
        if other_prefix + "_" in txt or "ADJ_" in txt:
            raise AssertionError(f"Cross-namespace ID leak in case file {cpath}")
        for ks in key_slices:
            if ks in txt:
                raise AssertionError(f"Private key material leaked into {cpath}")


def normalize_tree_mtimes(root_dir: Path) -> None:
    """Normalize atime/mtime on all files under root_dir to FIXED_EPOCH_UTC."""
    for fpath in sorted(root_dir.rglob("*")):
        if fpath.is_file():
            os.utime(fpath, (FIXED_EPOCH_UTC, FIXED_EPOCH_UTC))


def run_self_test(ev: Path) -> None:
    """Strictly offline self-test of randomization, no-overwrite, redaction, and isolation."""
    w1 = load_locked_master(ev)
    w2 = load_locked_master(ev)
    assert w1.equals(w2), "Locked master selection must be deterministic."
    pids = w1.loc[w1["selected"] == 1, "pair_id"].tolist()
    assert len(pids) == 119

    # 1. Independent CSPRNG key draws produce distinct permutations; same keys reproduce exactly
    k1 = generate_private_keys()
    k2 = generate_private_keys()
    assert k1["rater_A"] != k2["rater_A"]
    oa1 = hmac_order_ids(pids, k1["rater_A"], NAMESPACE_RATER_A)
    ob1 = hmac_order_ids(pids, k1["rater_B"], NAMESPACE_RATER_B)
    oadj1 = hmac_order_ids(pids, k1["adjudication"], NAMESPACE_ADJ)
    oa1_rep = hmac_order_ids(pids, k1["rater_A"], NAMESPACE_RATER_A)
    oa2 = hmac_order_ids(pids, k2["rater_A"], NAMESPACE_RATER_A)
    assert oa1 == oa1_rep, "HMAC ordering must be deterministic given fixed private key."
    assert oa1 != ob1 and oa1 != oadj1 and ob1 != oadj1
    assert oa1 != oa2 and oa1 != sorted(pids)

    # 2. Redaction regression tests (including all metadata cues found in v49 audit)
    proto = "https" + "://"
    sample_diff = "\n".join(
        [
            "diff --git a/src/foo/Bar.java b/src/foo/Bar.java",
            "index 1111111..2222222 100644",
            "--- a/src/foo/Bar.java",
            "+++ b/src/foo/Bar.java",
            "@@ -18,5 +18,5 @@ package com.google.errorprone.bugpatterns;",
            f" // Copyright (c) {proto}example.invalid/org/proj/blob/main/CONTRIBUTORS.txt",
            " // Licensed under the Apache License, Version 2.0",
            " // @author Jane Doe <jane@example.com>",
            " // prevents bug, see gh-7142 and matplotlib issues #20388 and #26972",
            " // add check in windows Fix 2557",
            "+if (x == null) return 0;",
        ]
    )
    red, stats = redact_diff_body(
        raw_diff=sample_diff,
        repo_slug="matplotlib__matplotlib",
        buggy_path="src/foo/Bar.java",
        clean_path="src/foo/Clean.java",
        commit_sha="a" * 40,
        parent_sha="b" * 40,
        language="java",
    )
    for leaked in [
        "com.google.errorprone",
        "jane@example.com",
        proto,
        "CONTRIBUTORS.txt",
        "Apache License",
        "gh-7142",
        "matplotlib",
        "#20388",
        "#26972",
        "2557",
        "src/foo/Bar.java",
    ]:
        assert leaked not in red, f"Redaction self-test failed for {leaked!r}"
    assert "if (x == null) return 0;" in red and stats["redaction_total"] > 0

    # 3. No-overwrite protection, non-blank refusal, and rater manual/README isolation
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp) / "audit_test"
        ra = td / "rater_A"
        rb = td / "rater_B"
        adm = td / "admin_restricted"
        (ra / "cases").mkdir(parents=True)
        (rb / "cases").mkdir(parents=True)
        adm.mkdir(parents=True)

        save_private_keys(adm / "private_randomization_keys.json", k1)
        loaded = load_private_keys(adm / "private_randomization_keys.json", ev, td)
        assert loaded == k1

        (ra / "MANUAL_RATER_A_ZH.md").write_text(
            build_rater_manual_zh("Rater A", "RA", "rater_A_annotations.csv"),
            encoding="utf-8",
        )
        (ra / "README_RATER_A_ZH.md").write_text(
            build_rater_readme_zh("Rater A", "RA", "rater_A_annotations.csv", "MANUAL_RATER_A_ZH.md"),
            encoding="utf-8",
        )
        (rb / "MANUAL_RATER_B_ZH.md").write_text(
            build_rater_manual_zh("Rater B", "RB", "rater_B_annotations.csv"),
            encoding="utf-8",
        )
        (rb / "README_RATER_B_ZH.md").write_text(
            build_rater_readme_zh("Rater B", "RB", "rater_B_annotations.csv", "MANUAL_RATER_B_ZH.md"),
            encoding="utf-8",
        )
        for prefix, rdir in [("RA", ra), ("RB", rb)]:
            csv_p = rdir / f"rater_{prefix[1]}_annotations.csv"
            with csv_p.open("w", encoding="utf-8-sig", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["rater_item_id", "language", "evidence_status", *RATER_BLANK_COLS])
                wr.writerow([f"{prefix}_001", "python", "available", "", "", "", ""])
            (rdir / "cases" / f"{prefix}_001.txt").write_text("dummy case\n", encoding="utf-8")
            normalize_tree_mtimes(rdir)

        audit_rater_directory(ra, "RA", "RB", "Rater B", k1, expected_case_count=1)
        audit_rater_directory(rb, "RB", "RA", "Rater A", k1, expected_case_count=1)

        # Default no-overwrite MUST raise FileExistsError
        try:
            check_existing_local_dir(td, overwrite_existing=False)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Default no-overwrite failed to reject existing files.")

        # With --overwrite-existing on strictly blank sheets: permitted
        check_existing_local_dir(td, overwrite_existing=True)

        # With a non-blank label cell: MUST refuse EVEN when overwrite_existing=True
        with (ra / "rater_A_annotations.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["rater_item_id", "language", "evidence_status", *RATER_BLANK_COLS])
            wr.writerow(["RA_001", "python", "available", "clear_fix", "x", "0", ""])
        try:
            check_existing_local_dir(td, overwrite_existing=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Non-blank annotation sheet was not protected against overwrite.")

    print(
        "audit49_prepare.py offline self-test PASS "
        "(CSPRNG HMAC-SHA256 independence, deterministic key rebuild, default no-overwrite, "
        "non-blank sheet protection, redaction rules, self-contained rater isolation, fixed mtime)."
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run strictly offline self-tests and exit.")
    parser.add_argument("--h1-pairs", type=Path, default=None, help="External Holdout-1 raw builder CSV")
    parser.add_argument("--h1-cache", type=Path, default=None, help="External Holdout-1 local Git cache dir")
    parser.add_argument("--h2-pairs", type=Path, default=None, help="External Holdout-2 raw builder CSV")
    parser.add_argument("--h2-cache", type=Path, default=None, help="External Holdout-2 local Git cache dir")
    parser.add_argument(
        "--v8-key",
        type=Path,
        default=None,
        help="Optional prior 32-pair Holdout-2 audit key JSON (reads ONLY pair_id field)",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=here,
        help="Bundled evidence directory containing locked master CSVs.",
    )
    parser.add_argument(
        "--sanitized-out",
        type=Path,
        default=here / "audit49_external_checks.csv",
        help="Output path for strictly sanitized aggregate verification CSV.",
    )
    parser.add_argument(
        "--sanitized-only",
        action="store_true",
        help="Compute and write ONLY --sanitized-out without generating keys or local review packets.",
    )
    parser.add_argument(
        "--local-audit-dir",
        type=Path,
        default=None,
        help="Output directory OUTSIDE the distribution package for local review materials.",
    )
    parser.add_argument(
        "--keys-file",
        type=Path,
        default=None,
        help="Optional existing administrator private_randomization_keys.json for explicit deterministic local rebuild.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Explicit administrator opt-in to overwrite existing blank sheets/mappings (never overwrites non-blank labels).",
    )
    args = parser.parse_args()

    ev = args.evidence_dir.resolve()
    if args.self_test:
        run_self_test(ev)
        return

    for flag, val in [
        ("--h1-pairs", args.h1_pairs),
        ("--h1-cache", args.h1_cache),
        ("--h2-pairs", args.h2_pairs),
        ("--h2-cache", args.h2_cache),
    ]:
        if val is None:
            parser.error(f"{flag} is required unless --self-test is specified.")

    local_dir: Path | None = None
    if not args.sanitized_only:
        if args.local_audit_dir is None:
            parser.error("--local-audit-dir is required unless --sanitized-only or --self-test is specified.")
        local_dir = args.local_audit_dir.resolve()
        # Guard against accidentally writing local review packets inside source/ or evidence/
        if ev in local_dir.parents or local_dir == ev or ev.parent in local_dir.parents or local_dir == ev.parent:
            raise ValueError(
                "Refusing to write local review packets inside the source/ distribution directory."
            )
        # Check no-overwrite & non-blank protection BEFORE doing any write work
        check_existing_local_dir(local_dir, overwrite_existing=args.overwrite_existing)

    # ------------------------------------------------------------------
    # PHASE 1: Public deterministic sample selection & sanitized checks
    # Completely independent of any private randomization key.
    # ------------------------------------------------------------------
    w = load_locked_master(ev)

    # Read external raw builder tables (read-only)
    ext_h1 = pd.read_csv(args.h1_pairs.resolve())
    ext_h2 = pd.read_csv(args.h2_pairs.resolve())
    ext_h1["cohort"] = "H1"
    ext_h2["cohort"] = "H2"
    ext_cols = [
        "pair_id",
        "cohort",
        "repo",
        "language",
        "commit_sha",
        "parent_sha",
        "buggy_path",
        "clean_path",
        "commits_12m_parent_buggy",
        "commits_12m_parent_clean",
    ]
    ext = pd.concat([ext_h1[ext_cols], ext_h2[ext_cols]], ignore_index=True)
    assert len(ext_h1) == 80 and len(ext_h2) == 160 and len(ext) == 240
    assert set(ext["pair_id"]) == set(w["pair_id"])

    merged = w.merge(
        ext,
        on=["pair_id", "cohort"],
        how="inner",
        suffixes=("_locked", "_ext"),
        validate="one_to_one",
    )
    assert len(merged) == 240
    assert (merged["repo_locked"] == merged["repo_ext"]).all(), "External repo mismatch"
    assert (merged["language_locked"] == merged["language_ext"].str.lower()).all(), "External language mismatch"
    merged["repo"] = merged["repo_locked"]
    merged["language"] = merged["language_locked"]
    merged["builder_diff_locked"] = (
        (merged["commits_12m_parent_buggy"].astype(int) != merged["cb"].astype(int))
        | (merged["commits_12m_parent_clean"].astype(int) != merged["cc"].astype(int))
    ).astype(int)

    # Read ONLY pair_id from prior 32-pair Holdout-2 audit key JSON
    v8_verified, v8_pids = read_v8_pair_ids_only(args.v8_key.resolve() if args.v8_key else None)
    if v8_verified:
        merged["prior32_overlap"] = merged["pair_id"].isin(v8_pids).astype(int)
    else:
        merged["prior32_overlap"] = -1  # unknown sentinel

    # Item-by-item read-only Git verification across ALL 240 rows + in-memory diff extraction on 119 selected rows
    h1_cache = args.h1_cache.resolve()
    h2_cache = args.h2_cache.resolve()

    git_records: dict[str, dict[str, Any]] = {}
    selected_diffs: dict[str, tuple[str, dict[str, int]]] = {}

    for (cohort, repo_name), grp in merged.groupby(["cohort", "repo"], sort=True):
        rdir = (h1_cache if cohort == "H1" else h2_cache) / str(repo_name)
        if not rdir.is_dir():
            for r in grp.itertuples(index=False):
                git_records[str(r.pair_id)] = {
                    "git_valid": 0,
                    "clean_unchanged": 0,
                    "evidence_status": "unavailable" if int(r.selected) == 1 else "not_sampled",
                    "evidence_reason": "missing_local_repo_cache",
                }
            continue

        queries: list[str] = []
        rows_list = list(grp.itertuples(index=False))
        for r in rows_list:
            queries.extend(
                [
                    str(r.commit_sha),
                    str(r.parent_sha),
                    f"{r.commit_sha}^1",
                    f"{r.parent_sha}:{r.buggy_path}",
                    f"{r.commit_sha}:{r.buggy_path}",
                    f"{r.parent_sha}:{r.clean_path}",
                    f"{r.commit_sha}:{r.clean_path}",
                ]
            )
        rc, out_b, _ = run_git_bytes(
            rdir,
            ["cat-file", "--batch-check"],
            stdin_bytes=("\n".join(queries) + "\n").encode("utf-8"),
        )
        if rc != 0:
            for r in rows_list:
                git_records[str(r.pair_id)] = {
                    "git_valid": 0,
                    "clean_unchanged": 0,
                    "evidence_status": "unavailable" if int(r.selected) == 1 else "not_sampled",
                    "evidence_reason": f"git_batch_check_failed_rc_{rc}",
                }
            continue

        lines = out_b.decode("utf-8", "replace").splitlines()
        assert len(lines) == len(queries)
        pos = 0
        for r in rows_list:
            c_l, p_l, p1_l, pb_l, cb_l, pc_l, cc_l = lines[pos : pos + 7]
            pos += 7
            reasons: list[str] = []
            if " commit " not in c_l:
                reasons.append("missing_commit_object")
            if " commit " not in p_l:
                reasons.append("missing_parent_object")
            if not p1_l.startswith(f"{r.parent_sha} commit "):
                reasons.append("first_parent_mismatch")
            if " blob " not in pb_l:
                reasons.append("missing_parent_buggy_blob")
            if " blob " not in cb_l:
                reasons.append("missing_commit_buggy_blob")
            if " blob " not in pc_l:
                reasons.append("missing_parent_clean_blob")
            if " blob " not in cc_l:
                reasons.append("missing_commit_clean_blob")

            pb_oid = pb_l.split()[0] if " blob " in pb_l else ""
            cb_oid = cb_l.split()[0] if " blob " in cb_l else ""
            pc_oid = pc_l.split()[0] if " blob " in pc_l else ""
            cc_oid = cc_l.split()[0] if " blob " in cc_l else ""

            if pb_oid and cb_oid and pb_oid == cb_oid:
                reasons.append("target_file_unchanged_in_commit")
            clean_unchanged = int(bool(pc_oid and cc_oid and pc_oid == cc_oid))

            git_valid = int(len(reasons) == 0)
            ev_status = "not_sampled"
            ev_reason = ";".join(reasons) if reasons else "ok"

            if int(r.selected) == 1:
                if git_valid == 1:
                    rcd, od, _ = run_git_bytes(
                        rdir,
                        [
                            "diff",
                            "--no-ext-diff",
                            "--no-renames",
                            f"-U{CONTEXT_LINES}",
                            str(r.parent_sha),
                            str(r.commit_sha),
                            "--",
                            str(r.buggy_path),
                        ],
                    )
                    raw_diff = od.decode("utf-8", "replace")
                    if rcd == 0 and raw_diff.strip():
                        redacted_diff, dstats = redact_diff_body(
                            raw_diff=raw_diff,
                            repo_slug=str(r.repo),
                            buggy_path=str(r.buggy_path),
                            clean_path=str(r.clean_path),
                            commit_sha=str(r.commit_sha),
                            parent_sha=str(r.parent_sha),
                            language=str(r.language),
                        )
                        selected_diffs[str(r.pair_id)] = (redacted_diff, dstats)
                        ev_status = "available"
                        ev_reason = "ok"
                    else:
                        ev_status = "unavailable"
                        ev_reason = f"empty_or_failed_diff_rc_{rcd}"
                else:
                    ev_status = "unavailable"

            git_records[str(r.pair_id)] = {
                "git_valid": git_valid,
                "clean_unchanged": clean_unchanged,
                "evidence_status": ev_status,
                "evidence_reason": ev_reason,
            }

    merged["git_valid"] = merged["pair_id"].map(lambda k: git_records[str(k)]["git_valid"])
    merged["clean_unchanged"] = merged["pair_id"].map(lambda k: git_records[str(k)]["clean_unchanged"])
    merged["evidence_status"] = merged["pair_id"].map(lambda k: git_records[str(k)]["evidence_status"])
    merged["evidence_reason"] = merged["pair_id"].map(lambda k: git_records[str(k)]["evidence_reason"])

    # Build strictly sanitized aggregate external-check table for distribution package
    san_rows: list[dict[str, object]] = []

    def agg_row(scope_type: str, scope_key: str, cohort_v: str, lang_v: str, df_sub: pd.DataFrame) -> dict[str, object]:
        sel = df_sub[df_sub["selected"] == 1]
        uns = df_sub[df_sub["selected"] == 0]
        if v8_verified:
            ov_tot = int(df_sub["prior32_overlap"].sum())
            ov_sel = int(sel["prior32_overlap"].sum())
            ov_uns = int(uns["prior32_overlap"].sum())
            ov_status = "verified"
        else:
            ov_tot = ov_sel = ov_uns = -1
            ov_status = "unknown"
        return {
            "scope_type": scope_type,
            "scope_key": scope_key,
            "cohort": cohort_v,
            "language": lang_v,
            "total_pairs": int(len(df_sub)),
            "selected_pairs": int(len(sel)),
            "unsampled_pairs": int(len(uns)),
            "git_checked_pairs": int(len(df_sub)),
            "git_valid_pairs": int(df_sub["git_valid"].sum()),
            "clean_unchanged_pairs": int(df_sub["clean_unchanged"].sum()),
            "evidence_available_selected": int((sel["evidence_status"] == "available").sum()),
            "evidence_unavailable_selected": int((sel["evidence_status"] != "available").sum()),
            "builder_diff_locked_pairs": int(df_sub["builder_diff_locked"].sum()),
            "prior32_overlap_status": ov_status,
            "prior32_overlap_total": ov_tot,
            "prior32_overlap_selected": ov_sel,
            "prior32_overlap_unsampled": ov_uns,
        }

    san_rows.append(agg_row("overall", "Pooled_24", "Pooled", "all", merged))
    for coh in ("H1", "H2"):
        san_rows.append(agg_row("cohort", coh, coh, "all", merged[merged["cohort"] == coh]))
    for lg in ("java", "python"):
        san_rows.append(agg_row("language", lg, "Pooled", lg, merged[merged["language"] == lg]))
    for st in STRATUM_ORDER:
        san_rows.append(agg_row("stratum", st, "Pooled", "all", merged[merged["stratum"] == st]))
    for (coh, lg, repo_name), g in merged.groupby(["cohort", "language", "repo"], sort=True):
        san_rows.append(agg_row("repo", str(repo_name), str(coh), str(lg), g))

    san_df = pd.DataFrame(san_rows)
    args.sanitized_out.parent.mkdir(parents=True, exist_ok=True)
    san_df.to_csv(args.sanitized_out, index=False)

    overall = san_df[san_df["scope_type"] == "overall"].iloc[0]
    if args.sanitized_only:
        print(
            f"Rebuilt sanitized aggregate external checks -> {args.sanitized_out} "
            f"(census={int(overall['selected_pairs'])}/240, git_valid={int(overall['git_valid_pairs'])}/240, "
            f"evidence_available={int(overall['evidence_available_selected'])}/119, "
            f"builder_diff_locked={int(overall['builder_diff_locked_pairs'])}, "
            f"prior32_overlap={int(overall['prior32_overlap_selected'])}/119 "
            f"[total={int(overall['prior32_overlap_total'])}/240], private_randomization=not_invoked)."
        )
        return

    # ------------------------------------------------------------------
    # PHASE 2: Private CSPRNG HMAC-SHA256 randomization & local review package
    # Strictly outside source/ distribution directory.
    # ------------------------------------------------------------------
    assert local_dir is not None
    sel_df = merged[merged["selected"] == 1].copy().reset_index(drop=True)
    assert len(sel_df) == 119
    selected_pids = sel_df["pair_id"].tolist()

    if args.keys_file is not None:
        private_keys = load_private_keys(args.keys_file, ev, local_dir)
        key_source_mode = "explicit_local_keys_file"
    else:
        private_keys = generate_private_keys()
        key_source_mode = "fresh_local_csprng"

    order_a = hmac_order_ids(selected_pids, private_keys["rater_A"], NAMESPACE_RATER_A)
    order_b = hmac_order_ids(selected_pids, private_keys["rater_B"], NAMESPACE_RATER_B)
    order_adj = hmac_order_ids(selected_pids, private_keys["adjudication"], NAMESPACE_ADJ)
    sorted_pids = sorted(selected_pids)
    assert order_a != order_b and order_a != order_adj and order_b != order_adj
    assert order_a != sorted_pids and order_b != sorted_pids and order_adj != sorted_pids

    pid_to_ra = {pid: f"RA_{i:03d}" for i, pid in enumerate(order_a, start=1)}
    pid_to_rb = {pid: f"RB_{i:03d}" for i, pid in enumerate(order_b, start=1)}
    pid_to_adj = {pid: f"ADJ_{i:03d}" for i, pid in enumerate(order_adj, start=1)}

    rater_a_dir = local_dir / "rater_A"
    rater_b_dir = local_dir / "rater_B"
    admin_dir = local_dir / "admin_restricted"
    (rater_a_dir / "cases").mkdir(parents=True, exist_ok=True)
    (rater_b_dir / "cases").mkdir(parents=True, exist_ok=True)
    admin_dir.mkdir(parents=True, exist_ok=True)

    # Remove any stale root MANUAL_ZH.md if explicitly overwriting an older layout
    stale_root_manual = local_dir / "MANUAL_ZH.md"
    if stale_root_manual.exists():
        stale_root_manual.unlink()

    # Persist private keys strictly inside admin_restricted/ (never printed or exported)
    keys_out_path = admin_dir / "private_randomization_keys.json"
    save_private_keys(keys_out_path, private_keys)

    # Write self-contained Chinese manuals and READMEs inside each rater folder (NO upward refs)
    manual_a_path = rater_a_dir / "MANUAL_RATER_A_ZH.md"
    readme_a_path = rater_a_dir / "README_RATER_A_ZH.md"
    manual_b_path = rater_b_dir / "MANUAL_RATER_B_ZH.md"
    readme_b_path = rater_b_dir / "README_RATER_B_ZH.md"
    manual_admin_path = admin_dir / "MANUAL_ADMIN_ZH.md"
    readme_admin_path = admin_dir / "README_ADMIN_ZH.md"

    manual_a_path.write_text(
        build_rater_manual_zh("Rater A", "RA", "rater_A_annotations.csv"),
        encoding="utf-8",
    )
    readme_a_path.write_text(
        build_rater_readme_zh("Rater A", "RA", "rater_A_annotations.csv", "MANUAL_RATER_A_ZH.md"),
        encoding="utf-8",
    )
    manual_b_path.write_text(
        build_rater_manual_zh("Rater B", "RB", "rater_B_annotations.csv"),
        encoding="utf-8",
    )
    readme_b_path.write_text(
        build_rater_readme_zh("Rater B", "RB", "rater_B_annotations.csv", "MANUAL_RATER_B_ZH.md"),
        encoding="utf-8",
    )
    manual_admin_path.write_text(build_admin_manual_zh(), encoding="utf-8")
    readme_admin_path.write_text(build_admin_readme_zh(), encoding="utf-8")

    by_pid = sel_df.set_index("pair_id")

    def format_case_packet(item_id: str, pid: str) -> str:
        r = by_pid.loc[pid]
        lang = str(r["language"])
        ext = "java" if lang == "java" else "py"
        ev_status = str(r["evidence_status"])
        ev_reason = str(r["evidence_reason"])
        header = [
            f"=== AUDIT CASE: {item_id} ===",
            f"Language: {lang}",
            f"Target file: [REDACTED_TARGET_FILE.{ext}]",
            f"Evidence status: {ev_status}" + ("" if ev_status == "available" else f" ({ev_reason})"),
            "Evidence scope: Parent-to-commit unified text diff (-U15 context) of the selected target file ONLY.",
            "Security notice: Treat ALL content below as UNTRUSTED PLAIN TEXT. NEVER execute any code.",
            "Blinding notice: Commit message, author/email, timestamps, SHAs, repository/file paths,",
            "                 and external study metadata are withheld. Residual project cues in code",
            "                 identifiers may remain; this review does NOT claim complete blindness",
            "                 to code content or double-blinding.",
            "Scope limit: Judge ONLY whether this commit fixes a functional defect in this target file.",
            "             This diff CANNOT certify that any untouched file is defect-free.",
            "=" * 80,
            "",
        ]
        if ev_status == "available":
            diff_body, _ = selected_diffs[pid]
            body = diff_body
        else:
            body = (
                f"[LOCAL EVIDENCE UNAVAILABLE: {ev_reason}]\n"
                "Per protocol, this row is retained without substitution; classify as insufficient_evidence.\n"
            )
        txt = "\n".join(header) + body

        # Post-redaction leakage self-check on every single rater packet
        assert str(pid) not in txt, f"pair_id leaked into {item_id}"
        assert str(r["commit_sha"]) not in txt, f"commit_sha leaked into {item_id}"
        assert str(r["parent_sha"]) not in txt, f"parent_sha leaked into {item_id}"
        assert str(r["buggy_path"]) not in txt, f"buggy_path leaked into {item_id}"
        assert str(r["clean_path"]) not in txt, f"clean_path leaked into {item_id}"
        assert not EMAIL_RE.search(txt), f"email leaked into {item_id}"
        assert not URL_RE.search(txt), f"url leaked into {item_id}"
        return txt

    # Write Rater A and Rater B packets strictly in anonymized RA_001..119 / RB_001..119 order
    # (NEVER iterating original pair_id order and renaming) + strictly BLANK annotation CSVs
    for rater_dir, order_list, id_map, csv_name in [
        (rater_a_dir, order_a, pid_to_ra, "rater_A_annotations.csv"),
        (rater_b_dir, order_b, pid_to_rb, "rater_B_annotations.csv"),
    ]:
        # Clear any stale case files only when explicit overwrite was authorized
        for old_txt in (rater_dir / "cases").glob("*.txt"):
            old_txt.unlink()
        csv_path = rater_dir / csv_name
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["rater_item_id", "language", "evidence_status", *RATER_BLANK_COLS])
            for pid in order_list:
                item_id = id_map[pid]
                r = by_pid.loc[pid]
                pkt = format_case_packet(item_id, pid)
                case_path = rater_dir / "cases" / f"{item_id}.txt"
                case_path.write_text(pkt, encoding="utf-8")
                writer.writerow([item_id, str(r["language"]), str(r["evidence_status"]), "", "", "", ""])
        # Normalize all file timestamps in rater_dir to a single constant UTC epoch
        normalize_tree_mtimes(rater_dir)

    # Write isolated administrator key mapping (NO private keys, NO per-case hashes, NO prior-32 fields)
    admin_rows: list[dict[str, object]] = []
    for pid in order_adj:
        r = by_pid.loc[pid]
        dstats = selected_diffs[pid][1] if pid in selected_diffs else {
            "hunks": 0,
            "added": 0,
            "deleted": 0,
            "total_lines": 0,
            "redaction_total": 0,
        }
        admin_rows.append(
            {
                "adj_id": pid_to_adj[pid],
                "rater_a_id": pid_to_ra[pid],
                "rater_b_id": pid_to_rb[pid],
                "pair_id": pid,
                "cohort": str(r["cohort"]),
                "repo": str(r["repo"]),
                "language": str(r["language"]),
                "stratum": str(r["stratum"]),
                "inclusion_prob": 1.0,
                "locked_cb": int(r["cb"]),
                "locked_cc": int(r["cc"]),
                "locked_hist": float(r["hist"]),
                "locked_linear_base": float(r["linear_base"]),
                "builder_cb": int(r["commits_12m_parent_buggy"]),
                "builder_cc": int(r["commits_12m_parent_clean"]),
                "builder_diff_locked": int(r["builder_diff_locked"]),
                "commit_sha": str(r["commit_sha"]),
                "parent_sha": str(r["parent_sha"]),
                "buggy_path": str(r["buggy_path"]),
                "clean_path": str(r["clean_path"]),
                "evidence_status": str(r["evidence_status"]),
                "evidence_reason": str(r["evidence_reason"]),
                "diff_hunks": int(dstats["hunks"]),
                "diff_added_lines": int(dstats["added"]),
                "diff_deleted_lines": int(dstats["deleted"]),
                "diff_total_lines": int(dstats["total_lines"]),
                "redaction_count": int(dstats["redaction_total"]),
            }
        )
    admin_df = pd.DataFrame(admin_rows)
    admin_csv = admin_dir / "admin_key_mapping.csv"
    admin_json = admin_dir / "admin_key_mapping.json"
    admin_df.to_csv(admin_csv, index=False, encoding="utf-8-sig")
    admin_json.write_text(json.dumps(admin_rows, indent=2) + "\n", encoding="utf-8")

    # Write strictly BLANK adjudication sheet
    adj_csv = admin_dir / "adjudication_sheet.csv"
    with adj_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "adj_id",
                "rater_a_id",
                "rater_b_id",
                "language",
                "evidence_status",
                *ADJ_BLANK_COLS,
            ]
        )
        for row in admin_rows:
            writer.writerow(
                [
                    row["adj_id"],
                    row["rater_a_id"],
                    row["rater_b_id"],
                    row["language"],
                    row["evidence_status"],
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )

    # Verify blankness of all three sheets before recording manifest
    for sheet_path, blank_cols in [
        (rater_a_dir / "rater_A_annotations.csv", RATER_BLANK_COLS),
        (rater_b_dir / "rater_B_annotations.csv", RATER_BLANK_COLS),
        (adj_csv, ADJ_BLANK_COLS),
    ]:
        chk = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
        assert len(chk) == 119, f"Unexpected row count in {sheet_path}"
        for col in blank_cols:
            assert (chk[col] == "").all(), f"Non-empty cell found in blank sheet {sheet_path}:{col}"

    # Write local integrity manifest (admin_restricted only; NO key values, NO key hashes,
    # NO old fixed seeds, NO per-case evidence SHA-256 fingerprints)
    manifest = {
        "protocol_version": "v50_priority4_blinding_patch",
        "human_labels_generated": 0,
        "ai_labels_generated": 0,
        "randomization_method": "HMAC-SHA256_local_CSPRNG_3x256bit",
        "key_source_mode": key_source_mode,
        "namespaces": {
            "rater_A": NAMESPACE_RATER_A,
            "rater_B": NAMESPACE_RATER_B,
            "adjudication": NAMESPACE_ADJ,
        },
        "private_keys_file": "admin_restricted/private_randomization_keys.json",
        "private_keys_exported_or_logged": False,
        "per_case_fingerprints_recorded": False,
        "rater_dirs_self_contained": True,
        "case_write_order": "anonymized_rater_id_ascending",
        "case_mtime_utc_epoch": FIXED_EPOCH_UTC,
        "claims_double_blind": False,
        "n_selected_census": 119,
        "n_unsampled_agreeing": 121,
        "n_total_locked": 240,
        "n_evidence_available": int((sel_df["evidence_status"] == "available").sum()),
        "n_evidence_unavailable": int((sel_df["evidence_status"] != "available").sum()),
        "prior32_overlap_verified": v8_verified,
        "prior32_overlap_in_119": int(sel_df["prior32_overlap"].sum()) if v8_verified else None,
        "prior32_old_keys_or_labels_copied": False,
        "sha256_non_key_non_case_files": {
            "rater_A/MANUAL_RATER_A_ZH.md": sha256_file(manual_a_path),
            "rater_A/README_RATER_A_ZH.md": sha256_file(readme_a_path),
            "rater_A/rater_A_annotations.csv": sha256_file(rater_a_dir / "rater_A_annotations.csv"),
            "rater_B/MANUAL_RATER_B_ZH.md": sha256_file(manual_b_path),
            "rater_B/README_RATER_B_ZH.md": sha256_file(readme_b_path),
            "rater_B/rater_B_annotations.csv": sha256_file(rater_b_dir / "rater_B_annotations.csv"),
            "admin_restricted/MANUAL_ADMIN_ZH.md": sha256_file(manual_admin_path),
            "admin_restricted/README_ADMIN_ZH.md": sha256_file(readme_admin_path),
            "admin_restricted/admin_key_mapping.csv": sha256_file(admin_csv),
            "admin_restricted/admin_key_mapping.json": sha256_file(admin_json),
            "admin_restricted/adjudication_sheet.csv": sha256_file(adj_csv),
        },
        "rater_a_case_count": len(list((rater_a_dir / "cases").glob("RA_*.txt"))),
        "rater_b_case_count": len(list((rater_b_dir / "cases").glob("RB_*.txt"))),
    }
    manifest_path = admin_dir / "local_build_manifest.json"
    manifest_txt = json.dumps(manifest, indent=2) + "\n"
    for kb in private_keys.values():
        assert kb.hex() not in manifest_txt and kb.hex()[:16] not in manifest_txt
    manifest_path.write_text(manifest_txt, encoding="utf-8")

    # Run full post-build leakage, self-containment, and timestamp self-audit on both rater dirs
    assert not (local_dir / "MANUAL_ZH.md").exists(), "Stratified manual must not sit at local_audit49 root."
    audit_rater_directory(rater_a_dir, "RA", "RB", "Rater B", private_keys, expected_case_count=119)
    audit_rater_directory(rater_b_dir, "RB", "RA", "Rater A", private_keys, expected_case_count=119)

    print(
        f"Prepared v50 local human-audit materials -> {local_dir} "
        f"(census={int(overall['selected_pairs'])}/240, git_valid={int(overall['git_valid_pairs'])}/240, "
        f"evidence_available={int(overall['evidence_available_selected'])}/119, "
        f"builder_diff_locked={int(overall['builder_diff_locked_pairs'])}, "
        f"prior32_overlap={int(overall['prior32_overlap_selected'])}/119 "
        f"[total={int(overall['prior32_overlap_total'])}/240], "
        f"randomization=HMAC-SHA256_local_CSPRNG[{key_source_mode}], "
        f"rater_dirs_self_contained=True, blank_sheets_verified=True, ai_labels=0)."
    )


if __name__ == "__main__":
    main()
