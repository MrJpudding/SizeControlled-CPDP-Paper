"""Parameterized read-only Git extractor for the v47 general-activity placebo diagnostic.

Implements the fixed post-hoc protocol recorded in placebo47_protocol.txt:
- Strictly read-only local Git (--no-optional-locks --no-lazy-fetch, no fetch,
  no network, no checkout, no cache mutation).
- Processes Holdout-2 (16 repos) first, then Holdout-1 (8 repos), in fixed
  alphabetical slug order with per-repo resumable checkpoints.
- No hardcoded local paths; outputs sanitized aggregate/per-group CSVs into
  --out-dir (for the anonymous replication package) and full local auditable
  SHA/path mappings + checkpoints into --audit-dir (outside the distribution
  package).

Usage example:
    python -X utf8 -B placebo47_extract.py \\
        --h2-pairs <holdout2_pairs.csv> --h2-cache <h2_repos_dir> \\
        --h1-pairs <holdout1_pairs.csv> --h1-cache <h1_repos_dir> \\
        --out-dir <sanitized_evidence_dir> --audit-dir <external_audit_dir> --resume
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from typing import Any

import pandas as pd

SEED_TAG = "seed42"
COMMIT_TS_MIN = int(datetime(2024, 6, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
COMMIT_TS_MAX = int(datetime(2026, 5, 29, 23, 59, 59, tzinfo=timezone.utc).timestamp())
HISTORY_DAYS = 365
FOLLOWUP_DAYS = 180
MIN_SLOC = 30
MAX_FILE_BYTES = 250_000
MIN_DIFF_LINES = 1
MAX_DIFF_LINES = 80
MAX_CANDIDATES_PER_ARM = 200
MAX_CTRL_SCAN = 180
MAX_GROUPS_PER_DIR = 5

REGULAR_BLOB_MODES = {"100644", "100755"}

# Exact Holdout-2 regexes (run_p5_step2a_build_holdout2_v2.py)
BUG_FIX_RE = re.compile(
    r"\b(fix|fixes|fixed|bug|defect|error|crash|npe|regression|issue)\b", re.I
)
NON_FUNC_RE = re.compile(
    r"\b(typo|javadoc|docstring|format|lint|flake8|ruff|mypy|black|checkstyle|"
    r"style|import|readme|changelog|bump|release|version|merge|revert|ci|"
    r"workflow|github|docs?)\b",
    re.I,
)
TEST_PATH_RE = re.compile(
    r"(^|/)(test|tests|testing|spec|specs|bench|benchmark|benchmarks|example|"
    r"examples|doc|docs|demo|sample|samples)/|Test\.java$|_test\.py$|^test_.*\.py$",
    re.I,
)


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    env["LC_ALL"] = "C"
    return env


def run_git_bytes(repo: Path, args: list[str], timeout: int = 300) -> tuple[int, bytes, bytes]:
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
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        timeout=timeout,
        env=git_env(),
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_git_ok(repo: Path, args: list[str], timeout: int = 300) -> str:
    rc, out, err = run_git_bytes(repo, args, timeout=timeout)
    if rc != 0:
        raise RuntimeError(
            f"git {' '.join(args[:6])} failed (rc={rc}): {err.decode('utf8', 'replace')[:300]}"
        )
    return out.decode("utf8", "replace")


def hash_key(*parts: str) -> str:
    msg = "|".join(parts).encode("utf8")
    return hashlib.sha256(msg).hexdigest()


def utc_quarter(ts: int) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    q = (dt.month - 1) // 3 + 1
    return f"{dt.year}-Q{q}"


def is_prod_source(path: str, lang: str) -> bool:
    ext = ".java" if lang == "java" else ".py"
    if not path.endswith(ext):
        return False
    if TEST_PATH_RE.search(path):
        return False
    if path.endswith("__init__.py") or path.endswith("package-info.java"):
        return False
    return True


def count_sloc_fast(text: str, lang: str) -> int:
    """Exact Holdout-2 deterministic SLOC counter."""
    if lang == "java":
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        sloc = 0
        for ln in text.splitlines():
            s = ln.strip()
            if not s or s.startswith("//") or s.startswith("*"):
                continue
            sloc += 1
        return sloc
    sloc = 0
    in_triple = None
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if in_triple:
            if in_triple in s:
                in_triple = None
            continue
        if s.startswith('"""') or s.startswith("'''"):
            q = s[:3]
            if s.count(q) == 1:
                in_triple = q
            continue
        sloc += 1
    return sloc


def decode_source_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore")


class BatchBlobReader:
    """Persistent read-only `git cat-file --batch` reader with per-OID SLOC cache."""

    def __init__(self, repo: Path, lang: str) -> None:
        self.repo = repo
        self.lang = lang
        self.cache: dict[str, tuple[bool, int, int]] = {}
        self.proc = sp.Popen(
            [
                "git",
                "--no-optional-locks",
                "--no-lazy-fetch",
                "-C",
                str(repo),
                "cat-file",
                "--batch",
            ],
            stdin=sp.PIPE,
            stdout=sp.PIPE,
            stderr=sp.PIPE,
            env=git_env(),
        )

    def inspect_blob(self, oid: str) -> tuple[bool, int, int]:
        """Return (ok_blob, byte_size, sloc). Caches by blob OID."""
        cached = self.cache.get(oid)
        if cached is not None:
            return cached
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((oid + "\n").encode("ascii"))
        self.proc.stdin.flush()
        header = self.proc.stdout.readline()
        if not header:
            res = (False, 0, 0)
            self.cache[oid] = res
            return res
        parts = header.decode("ascii", "replace").strip().split()
        if len(parts) < 3 or parts[1] != "blob":
            res = (False, 0, 0)
            self.cache[oid] = res
            return res
        size = int(parts[2])
        data = self.proc.stdout.read(size)
        _nl = self.proc.stdout.read(1)
        if len(data) != size or size <= 0 or size > MAX_FILE_BYTES:
            res = (False, size, 0)
            self.cache[oid] = res
            return res
        sloc = count_sloc_fast(decode_source_bytes(data), self.lang)
        res = (True, size, sloc)
        self.cache[oid] = res
        return res

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def process_repository(slug: str, cohort: str, lang: str, repo: Path) -> dict[str, Any]:
    t_start = time.time()
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"Missing .git directory for repository: {slug}")

    # 1. Lock HEAD and shallow boundaries
    head_sha = run_git_ok(repo, ["rev-parse", "HEAD"], timeout=60).strip()
    is_shallow = (
        run_git_ok(repo, ["rev-parse", "--is-shallow-repository"], timeout=60).strip().lower()
        == "true"
    )
    shallow_path = Path(
        run_git_ok(repo, ["rev-parse", "--path-format=absolute", "--git-path", "shallow"], timeout=60).strip()
    )
    if shallow_path.is_file():
        boundary_list = sorted(
            {ln.strip() for ln in shallow_path.read_text(encoding="utf8").splitlines() if ln.strip()}
        )
    else:
        boundary_list = []
    boundary_set = set(boundary_list)
    boundary_sha256 = hashlib.sha256("\n".join(boundary_list).encode("utf8")).hexdigest()

    rev_lines = run_git_ok(repo, ["rev-list", "--timestamp", head_sha], timeout=240).splitlines()
    all_ts = [int(ln.split()[0]) for ln in rev_lines if ln.strip()]
    if not all_ts:
        raise RuntimeError(f"Empty rev-list for {slug}")
    oldest_ts = min(all_ts)
    newest_ts = max(all_ts)
    n_reachable_all = len(all_ts)

    # 2. Scan first-parent non-merge commits with --raw (no renames)
    raw_log = run_git_ok(
        repo,
        [
            "log",
            "--first-parent",
            "--no-merges",
            "--no-renames",
            "--no-ext-diff",
            "--no-abbrev",
            "--raw",
            "--format=__COMMIT__%H\x1f%P\x1f%ct\x1f%s",
            head_sha,
        ],
        timeout=300,
    )

    total_fp_nonmerge = 0
    in_window_single_parent = 0
    excluded_non_func = 0
    arm_subject_counts = {"kw": 0, "nonkw": 0}
    arm_raw_cands: dict[str, list[dict[str, Any]]] = {"kw": [], "nonkw": []}

    cur: dict[str, Any] | None = None

    def flush_commit(c: dict[str, Any]) -> None:
        nonlocal total_fp_nonmerge, in_window_single_parent, excluded_non_func
        total_fp_nonmerge += 1
        parents = c["parents"]
        ts = c["ts"]
        if len(parents) != 1:
            return
        if not (COMMIT_TS_MIN <= ts <= COMMIT_TS_MAX):
            return
        in_window_single_parent += 1
        subj = c["subject"]
        if NON_FUNC_RE.search(subj):
            excluded_non_func += 1
            return
        arm = "kw" if BUG_FIX_RE.search(subj) else "nonkw"
        arm_subject_counts[arm] += 1

        prod_entries = [e for e in c["entries"] if is_prod_source(e["path"], lang)]
        if len(prod_entries) != 1:
            return
        pe = prod_entries[0]
        if pe["status"] != "M":
            return
        if pe["old_mode"] not in REGULAR_BLOB_MODES or pe["new_mode"] not in REGULAR_BLOB_MODES:
            return
        if pe["old_oid"] == "0" * len(pe["old_oid"]) or pe["new_oid"] == "0" * len(pe["new_oid"]):
            return
        arm_raw_cands[arm].append(
            {
                "sha": c["sha"],
                "parent": parents[0],
                "ts": ts,
                "quarter": utc_quarter(ts),
                "touched_path": pe["path"],
                "old_oid": pe["old_oid"],
                "new_oid": pe["new_oid"],
                "all_touched_paths": {e["path"] for e in c["entries"]},
                "sort_key": hash_key(SEED_TAG, "commit", slug, arm, c["sha"]),
            }
        )

    for line in raw_log.splitlines():
        if line.startswith("__COMMIT__"):
            if cur is not None:
                flush_commit(cur)
            parts = line[len("__COMMIT__") :].split("\x1f", 3)
            if len(parts) < 4:
                cur = None
                continue
            sha, p_str, ts_s, subj = parts
            cur = {
                "sha": sha.strip(),
                "parents": p_str.strip().split(),
                "ts": int(ts_s),
                "subject": subj,
                "entries": [],
            }
        elif cur is not None and line.startswith(":"):
            meta_part, _, path_part = line.partition("\t")
            if not path_part:
                continue
            mcols = meta_part[1:].split()
            if len(mcols) < 5:
                continue
            cur["entries"].append(
                {
                    "old_mode": mcols[0],
                    "new_mode": mcols[1],
                    "old_oid": mcols[2],
                    "new_oid": mcols[3],
                    "status": mcols[4],
                    "path": path_part,
                }
            )
    if cur is not None:
        flush_commit(cur)

    # 3. Evaluate up to 200 hashed candidates per arm, strictly blind to history
    funnel: dict[str, dict[str, int]] = {}
    surviving: dict[str, list[dict[str, Any]]] = {"kw": [], "nonkw": []}

    reader = BatchBlobReader(repo, lang)
    try:
        for arm in ("kw", "nonkw"):
            raw_list = sorted(arm_raw_cands[arm], key=lambda x: x["sort_key"])
            n_single_m = len(raw_list)
            eval_list = raw_list[:MAX_CANDIDATES_PER_ARM]
            frec = {
                "total_first_parent_nonmerge": total_fp_nonmerge,
                "in_window_single_parent": in_window_single_parent,
                "excluded_non_func_regex": excluded_non_func,
                "arm_subject_matched": arm_subject_counts[arm],
                "arm_single_prod_m": n_single_m,
                "arm_truncated_cap200": max(0, n_single_m - MAX_CANDIDATES_PER_ARM),
                "arm_eval_candidates": len(eval_list),
                "excl_diff_non_numeric": 0,
                "excl_diff_lines_range": 0,
                "excl_touched_blob_missing_or_size": 0,
                "excl_touched_sloc_lt30": 0,
                "excl_no_ctrl_tree": 0,
                "excl_no_caliper_ctrl_180": 0,
                "surviving_pairs_total": 0,
                "surviving_pairs_short": 0,
                "surviving_pairs_long": 0,
            }

            # Batch numstat for all eval_list commits in one git call
            diff_map: dict[tuple[str, str], tuple[bool, int]] = {}
            if eval_list:
                shas = [c["sha"] for c in eval_list]
                num_out = run_git_ok(
                    repo,
                    [
                        "log",
                        "--no-walk=unsorted",
                        "--no-renames",
                        "--no-ext-diff",
                        "--numstat",
                        "--format=@@%H",
                        *shas,
                    ],
                    timeout=240,
                )
                cur_sha = ""
                for ln in num_out.splitlines():
                    if ln.startswith("@@"):
                        cur_sha = ln[2:].strip()
                    elif cur_sha and "\t" in ln:
                        cols = ln.split("\t", 2)
                        if len(cols) == 3:
                            a_s, b_s, p_s = cols
                            if a_s.isdigit() and b_s.isdigit():
                                diff_map[(cur_sha, p_s)] = (True, int(a_s) + int(b_s))
                            else:
                                diff_map[(cur_sha, p_s)] = (False, -1)

            for c in eval_list:
                tpath = c["touched_path"]
                num_info = diff_map.get((c["sha"], tpath))
                if num_info is None or not num_info[0]:
                    frec["excl_diff_non_numeric"] += 1
                    continue
                diff_lines = num_info[1]
                if not (MIN_DIFF_LINES <= diff_lines <= MAX_DIFF_LINES):
                    frec["excl_diff_lines_range"] += 1
                    continue

                # Touched parent blob check
                ok_b, t_bytes, t_sloc = reader.inspect_blob(c["old_oid"])
                if not ok_b:
                    frec["excl_touched_blob_missing_or_size"] += 1
                    continue
                if t_sloc < MIN_SLOC:
                    frec["excl_touched_sloc_lt30"] += 1
                    continue

                # Parent tree untouched prod files
                rc_t, out_t, _ = run_git_bytes(
                    repo, ["ls-tree", "-r", "--full-tree", c["parent"]], timeout=60
                )
                if rc_t != 0:
                    frec["excl_no_ctrl_tree"] += 1
                    continue
                ctrl_pool: list[tuple[str, str, str]] = []
                for ln in out_t.decode("utf8", "replace").splitlines():
                    meta_t, _, fp_t = ln.partition("\t")
                    if not fp_t or fp_t in c["all_touched_paths"]:
                        continue
                    mc = meta_t.split()
                    if len(mc) < 3 or mc[1] != "blob" or mc[0] not in REGULAR_BLOB_MODES:
                        continue
                    if not is_prod_source(fp_t, lang):
                        continue
                    ctrl_pool.append(
                        (hash_key(SEED_TAG, "ctrl", slug, arm, c["sha"], fp_t), fp_t, mc[2])
                    )
                if not ctrl_pool:
                    frec["excl_no_ctrl_tree"] += 1
                    continue

                ctrl_pool.sort(key=lambda x: x[0])
                matched_ctrl = None
                for _, cpath, coid in ctrl_pool[:MAX_CTRL_SCAN]:
                    ok_c, c_bytes, c_sloc = reader.inspect_blob(coid)
                    if not ok_c or c_sloc < MIN_SLOC:
                        continue
                    if c_sloc == t_sloc:
                        continue
                    lo_s = min(t_sloc, c_sloc)
                    hi_s = max(t_sloc, c_sloc)
                    if 10 * hi_s > 11 * lo_s:
                        continue
                    direction = "short" if t_sloc < c_sloc else "long"
                    matched_ctrl = {
                        "ctrl_path": cpath,
                        "ctrl_bytes": c_bytes,
                        "ctrl_sloc": c_sloc,
                        "direction": direction,
                    }
                    break

                if matched_ctrl is None:
                    frec["excl_no_caliper_ctrl_180"] += 1
                    continue

                frec["surviving_pairs_total"] += 1
                if matched_ctrl["direction"] == "short":
                    frec["surviving_pairs_short"] += 1
                else:
                    frec["surviving_pairs_long"] += 1

                surviving[arm].append(
                    {
                        "sha": c["sha"],
                        "parent": c["parent"],
                        "ts": c["ts"],
                        "quarter": c["quarter"],
                        "touched_path": tpath,
                        "touched_bytes": t_bytes,
                        "touched_sloc": t_sloc,
                        "diff_lines": diff_lines,
                        "ctrl_path": matched_ctrl["ctrl_path"],
                        "ctrl_bytes": matched_ctrl["ctrl_bytes"],
                        "ctrl_sloc": matched_ctrl["ctrl_sloc"],
                        "direction": matched_ctrl["direction"],
                        "sort_key": c["sort_key"],
                    }
                )
            funnel[arm] = frec
    finally:
        reader.close()

    # 4. Deterministic cross-arm matching within (repo, quarter, direction), no commit reuse
    by_qd: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"kw": [], "nonkw": []}
    )
    for arm in ("kw", "nonkw"):
        for item in surviving[arm]:
            by_qd[(item["quarter"], item["direction"])][arm].append(item)

    formed_by_dir: dict[str, list[dict[str, Any]]] = {"short": [], "long": []}
    for (qtr, direction), buckets in sorted(by_qd.items()):
        kw_b = sorted(buckets["kw"], key=lambda x: x["sort_key"])
        nk_b = sorted(buckets["nonkw"], key=lambda x: x["sort_key"])
        m_cell = min(len(kw_b), len(nk_b))
        for i in range(m_cell):
            k_item = kw_b[i]
            n_item = nk_b[i]
            formed_by_dir[direction].append(
                {
                    "quarter": qtr,
                    "direction": direction,
                    "kw": k_item,
                    "nonkw": n_item,
                    "group_sort_key": hash_key(
                        SEED_TAG, "group", slug, direction, k_item["sha"], n_item["sha"]
                    ),
                }
            )

    for direction in ("short", "long"):
        formed_by_dir[direction].sort(key=lambda x: x["group_sort_key"])

    n_before_short = len(formed_by_dir["short"])
    n_before_long = len(formed_by_dir["long"])
    m_dir = min(MAX_GROUPS_PER_DIR, n_before_short, n_before_long)
    selected_groups = formed_by_dir["short"][:m_dir] + formed_by_dir["long"][:m_dir]

    # Assert zero commit reuse across selected groups
    used_commits: set[str] = set()
    for g in selected_groups:
        for arm in ("kw", "nonkw"):
            sha = g[arm]["sha"]
            assert sha not in used_commits, f"Duplicate commit {sha} in {slug}"
            used_commits.add(sha)

    # 5. Secondary 180d future keyword-touch index on HEAD (NEVER enters predictor!)
    file_bugfix_ts: dict[str, list[int]] = defaultdict(list)
    if selected_groups:
        ctrl_paths_needed = {
            g[arm]["ctrl_path"] for g in selected_groups for arm in ("kw", "nonkw")
        }
        fut_out = run_git_ok(
            repo,
            [
                "log",
                "--no-merges",
                "--no-renames",
                "--no-ext-diff",
                "--format=@@%ct\x1f%s",
                "--name-only",
                head_sha,
                "--",
                *sorted(ctrl_paths_needed),
            ],
            timeout=240,
        )
        cur_ts = 0
        cur_is_kw = False
        for ln in fut_out.splitlines():
            if ln.startswith("@@"):
                ts_s, _, subj = ln[2:].partition("\x1f")
                cur_ts = int(ts_s)
                cur_is_kw = bool(BUG_FIX_RE.search(subj))
            elif cur_is_kw and ln.strip():
                fp = ln.strip()
                if fp in ctrl_paths_needed:
                    file_bugfix_ts[fp].append(cur_ts)

    # 6. History39-identical parent-reachable 365-day literal-path non-merge counts
    group_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    hist_missing = {"kw": 0, "nonkw": 0}

    if selected_groups:
        unique_parents = sorted(
            {g[arm]["parent"] for g in selected_groups for arm in ("kw", "nonkw")}
        )
        unique_paths = sorted(
            {
                p
                for g in selected_groups
                for arm in ("kw", "nonkw")
                for p in (g[arm]["touched_path"], g[arm]["ctrl_path"])
            }
        )
        path_set = set(unique_paths)
        events: dict[str, dict[str, int]] = {p: {} for p in unique_paths}

        hist_log_ok = True
        hist_log_err = ""
        rc_h, out_h, err_h = run_git_bytes(
            repo,
            [
                "log",
                "--full-history",
                "--no-merges",
                "--no-renames",
                "--no-ext-diff",
                "--format=@@%H %ct",
                "--name-only",
                *unique_parents,
                "--",
                *unique_paths,
            ],
            timeout=300,
        )
        if rc_h != 0:
            hist_log_ok = False
            hist_log_err = err_h.decode("utf8", "replace")[:200]
        else:
            cur_h_sha = ""
            cur_h_ts = 0
            for ln in out_h.decode("utf8", "replace").splitlines():
                if ln.startswith("@@"):
                    p2 = ln[2:].split(" ", 1)
                    if len(p2) == 2:
                        cur_h_sha = p2[0].strip()
                        cur_h_ts = int(p2[1].strip())
                elif cur_h_sha and ln.strip():
                    fp = ln.strip()
                    if fp in path_set:
                        events[fp][cur_h_sha] = cur_h_ts

        # Cache parent ancestor maps (different arms could theoretically share a parent if adjacent)
        anc_cache: dict[str, tuple[bool, dict[str, int], str]] = {}

        def get_ancestors(parent_sha: str) -> tuple[bool, dict[str, int], str]:
            if parent_sha in anc_cache:
                return anc_cache[parent_sha]
            rc_a, out_a, err_a = run_git_bytes(
                repo, ["rev-list", "--timestamp", parent_sha], timeout=240
            )
            if rc_a != 0:
                res = (False, {}, err_a.decode("utf8", "replace")[:200])
                anc_cache[parent_sha] = res
                return res
            anc_d: dict[str, int] = {}
            for ln in out_a.decode("utf8", "replace").splitlines():
                sp2 = ln.split()
                if len(sp2) >= 2:
                    anc_d[sp2[1]] = int(sp2[0])
            if parent_sha not in anc_d:
                res = (False, {}, "parent_not_in_rev_list")
            else:
                res = (True, anc_d, "")
            anc_cache[parent_sha] = res
            return res

        for idx, g in enumerate(selected_groups, start=1):
            gid = f"P47_{cohort}_{slug}_G{idx:02d}"
            grec: dict[str, Any] = {
                "group_id": gid,
                "repo": slug,
                "cohort": cohort,
                "language": lang,
                "quarter": g["quarter"],
                "direction": g["direction"],
            }
            arec: dict[str, Any] = {
                "group_id": gid,
                "repo": slug,
                "cohort": cohort,
                "language": lang,
                "quarter": g["quarter"],
                "direction": g["direction"],
            }
            for arm in ("kw", "nonkw"):
                it = g[arm]
                grec[f"{arm}_commit_ts"] = int(it["ts"])
                grec[f"{arm}_sloc_t"] = int(it["touched_sloc"])
                grec[f"{arm}_sloc_c"] = int(it["ctrl_sloc"])
                grec[f"{arm}_bytes_t"] = int(it["touched_bytes"])
                grec[f"{arm}_bytes_c"] = int(it["ctrl_bytes"])
                grec[f"{arm}_diff_lines"] = int(it["diff_lines"])

                obs_180d = int(newest_ts >= int(it["ts"]) + FOLLOWUP_DAYS * 86400)
                fut_cnt = sum(
                    1
                    for x in file_bugfix_ts.get(it["ctrl_path"], [])
                    if int(it["ts"]) < x <= int(it["ts"]) + FOLLOWUP_DAYS * 86400
                )
                grec[f"{arm}_obs_180d"] = obs_180d
                grec[f"{arm}_ctrl_future_kw_180d"] = int(fut_cnt)
                grec[f"{arm}_clean_180d"] = int(obs_180d == 1 and fut_cnt == 0)

                arec[f"{arm}_commit_sha"] = it["sha"]
                arec[f"{arm}_parent_sha"] = it["parent"]
                arec[f"{arm}_touched_path"] = it["touched_path"]
                arec[f"{arm}_ctrl_path"] = it["ctrl_path"]

                # Verify commit^1 == parent and compute parent-reachable 365d counts
                rc_p, out_p, err_p = run_git_bytes(repo, ["rev-parse", f"{it['sha']}^1"], timeout=30)
                parent_ok = rc_p == 0 and out_p.decode("utf8", "replace").strip() == it["parent"]
                if not hist_log_ok or not parent_ok:
                    hist_missing[arm] += 1
                    grec[f"{arm}_hist_ok"] = 0
                    grec[f"{arm}_parent_ts"] = None
                    grec[f"{arm}_shallow_inside"] = None
                    grec[f"{arm}_older"] = None
                    grec[f"{arm}_coverage_warning"] = None
                    grec[f"{arm}_c_t"] = None
                    grec[f"{arm}_c_c"] = None
                    arec[f"{arm}_hist_error"] = hist_log_err or (
                        err_p.decode("utf8", "replace")[:200] if rc_p != 0 else "parent_mismatch"
                    )
                    continue

                anc_ok, anc, anc_err = get_ancestors(it["parent"])
                if not anc_ok:
                    hist_missing[arm] += 1
                    grec[f"{arm}_hist_ok"] = 0
                    grec[f"{arm}_parent_ts"] = None
                    grec[f"{arm}_shallow_inside"] = None
                    grec[f"{arm}_older"] = None
                    grec[f"{arm}_coverage_warning"] = None
                    grec[f"{arm}_c_t"] = None
                    grec[f"{arm}_c_c"] = None
                    arec[f"{arm}_hist_error"] = anc_err
                    continue

                t_p = anc[it["parent"]]
                lower = t_p - HISTORY_DAYS * 86400
                shallow_in = sum(anc[k] > lower for k in (boundary_set & anc.keys()))
                older_flag = int(min(anc.values()) <= lower)
                cov_warn = int(shallow_in > 0 or older_flag == 0)

                c_t = sum(
                    1
                    for h_sha, h_ts in events[it["touched_path"]].items()
                    if h_sha in anc and lower < h_ts <= t_p
                )
                c_c = sum(
                    1
                    for h_sha, h_ts in events[it["ctrl_path"]].items()
                    if h_sha in anc and lower < h_ts <= t_p
                )
                grec[f"{arm}_hist_ok"] = 1
                grec[f"{arm}_parent_ts"] = int(t_p)
                grec[f"{arm}_shallow_inside"] = int(shallow_in)
                grec[f"{arm}_older"] = int(older_flag)
                grec[f"{arm}_coverage_warning"] = int(cov_warn)
                grec[f"{arm}_c_t"] = int(c_t)
                grec[f"{arm}_c_c"] = int(c_c)
                arec[f"{arm}_hist_error"] = ""

            # Record anonymized within-group path sharing indicator (no paths leaked)
            kw_paths = {g["kw"]["touched_path"], g["kw"]["ctrl_path"]}
            nk_paths = {g["nonkw"]["touched_path"], g["nonkw"]["ctrl_path"]}
            grec["within_group_shared_path"] = int(bool(kw_paths & nk_paths))
            group_rows.append(grec)
            audit_rows.append(arec)

    # 7. File reuse & support-loss stats
    kw_t_paths = [g["kw"]["touched_path"] for g in selected_groups]
    kw_c_paths = [g["kw"]["ctrl_path"] for g in selected_groups]
    nk_t_paths = [g["nonkw"]["touched_path"] for g in selected_groups]
    nk_c_paths = [g["nonkw"]["ctrl_path"] for g in selected_groups]
    cross_arm_touched_overlap = len(set(kw_t_paths) & set(nk_t_paths))
    within_group_shared = sum(r["within_group_shared_path"] for r in group_rows)

    funnel_rows: list[dict[str, Any]] = []
    for arm, t_list, c_list in (
        ("kw", kw_t_paths, kw_c_paths),
        ("nonkw", nk_t_paths, nk_c_paths),
    ):
        fr = dict(funnel[arm])
        n_fin = len(selected_groups)
        u_t = len(set(t_list))
        u_c = len(set(c_list))
        fr.update(
            {
                "repo": slug,
                "cohort": cohort,
                "language": lang,
                "arm": arm,
                "matched_groups_before_cap_short": n_before_short,
                "matched_groups_before_cap_long": n_before_long,
                "final_groups_per_dir": m_dir,
                "final_groups_total": n_fin,
                "support_loss_vs_10": 10 - n_fin,
                "unique_touched_paths": u_t,
                "unique_ctrl_paths": u_c,
                "reused_touched_pairs": n_fin - u_t,
                "reused_ctrl_pairs": n_fin - u_c,
                "cross_arm_shared_touched_paths": cross_arm_touched_overlap,
                "within_group_shared_any_path": within_group_shared,
                "hist_missing_pairs": hist_missing[arm],
            }
        )
        funnel_rows.append(fr)

    elapsed_sec = round(time.time() - t_start, 2)
    manifest_row = {
        "repo": slug,
        "cohort": cohort,
        "language": lang,
        "head_sha": head_sha,
        "is_shallow": int(is_shallow),
        "n_shallow_boundaries": len(boundary_list),
        "shallow_boundaries_sha256": boundary_sha256,
        "oldest_reachable_ts": int(oldest_ts),
        "newest_reachable_ts": int(newest_ts),
        "n_reachable_commits": int(n_reachable_all),
        "n_first_parent_nonmerge": int(total_fp_nonmerge),
        "final_groups_total": len(selected_groups),
    }

    return {
        "repo": slug,
        "cohort": cohort,
        "language": lang,
        "elapsed_sec": elapsed_sec,
        "manifest": manifest_row,
        "shallow_boundaries": boundary_list,
        "funnel": funnel_rows,
        "groups": group_rows,
        "audit_map": audit_rows,
    }


def load_repo_specs(
    h2_pairs: Path, h2_cache: Path, h1_pairs: Path, h1_cache: Path, cohorts: list[str]
) -> list[tuple[str, str, str, Path]]:
    specs: list[tuple[str, str, str, Path]] = []
    cohort_map = {
        "H2": (h2_pairs, h2_cache),
        "H1": (h1_pairs, h1_cache),
    }
    for cohort in cohorts:
        csv_p, cache_p = cohort_map[cohort]
        df = pd.read_csv(csv_p)
        repo_langs = df.groupby("repo")["language"].first().to_dict()
        for slug in sorted(repo_langs.keys()):
            specs.append((slug, cohort, str(repo_langs[slug]), cache_p / slug))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h2-pairs", type=Path, required=True, help="Holdout-2 pairs CSV.")
    parser.add_argument("--h2-cache", type=Path, required=True, help="Holdout-2 local Git cache dir.")
    parser.add_argument("--h1-pairs", type=Path, required=True, help="Holdout-1 pairs CSV.")
    parser.add_argument("--h1-cache", type=Path, required=True, help="Holdout-1 local Git cache dir.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Sanitized output dir (source/evidence).")
    parser.add_argument("--audit-dir", type=Path, required=True, help="External local audit & checkpoint dir.")
    parser.add_argument("--cohorts", default="H2,H1", help="Comma-separated cohort order (default: H2,H1).")
    parser.add_argument("--resume", action="store_true", help="Reuse completed per-repo checkpoints.")
    args = parser.parse_args()

    cohorts = [c.strip().upper() for c in args.cohorts.split(",") if c.strip()]
    specs = load_repo_specs(
        args.h2_pairs.resolve(),
        args.h2_cache.resolve(),
        args.h1_pairs.resolve(),
        args.h1_cache.resolve(),
        cohorts,
    )

    out_dir = args.out_dir.resolve()
    audit_dir = args.audit_dir.resolve()
    ckpt_dir = audit_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for idx, (slug, cohort, lang, repo_dir) in enumerate(specs, start=1):
        ckpt_path = ckpt_dir / f"{cohort}__{slug}.json"
        if args.resume and ckpt_path.is_file():
            data = json.loads(ckpt_path.read_text(encoding="utf8"))
            results.append(data)
            m = data["manifest"]
            print(
                f"[{idx:02d}/{len(specs)}] RESUME {cohort} {slug:34s} groups={m['final_groups_total']:2d} "
                f"shallow={m['is_shallow']}({m['n_shallow_boundaries']})",
                flush=True,
            )
            continue

        print(f"[{idx:02d}/{len(specs)}] RUN    {cohort} {slug:34s} ({lang})...", flush=True)
        data = process_repository(slug, cohort, lang, repo_dir)
        ckpt_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        results.append(data)
        m = data["manifest"]
        f_kw = [f for f in data["funnel"] if f["arm"] == "kw"][0]
        f_nk = [f for f in data["funnel"] if f["arm"] == "nonkw"][0]
        print(
            f"         DONE   groups={m['final_groups_total']:2d} "
            f"(kw_surv={f_kw['surviving_pairs_total']}/{f_kw['arm_eval_candidates']}, "
            f"nonkw_surv={f_nk['surviving_pairs_total']}/{f_nk['arm_eval_candidates']}, "
            f"pre_cap={f_kw['matched_groups_before_cap_short']}s/{f_kw['matched_groups_before_cap_long']}l) "
            f"in {data['elapsed_sec']:.1f}s",
            flush=True,
        )

    manifest_df = pd.DataFrame([r["manifest"] for r in results])
    funnel_cols = [
        "repo",
        "cohort",
        "language",
        "arm",
        "total_first_parent_nonmerge",
        "in_window_single_parent",
        "excluded_non_func_regex",
        "arm_subject_matched",
        "arm_single_prod_m",
        "arm_truncated_cap200",
        "arm_eval_candidates",
        "excl_diff_non_numeric",
        "excl_diff_lines_range",
        "excl_touched_blob_missing_or_size",
        "excl_touched_sloc_lt30",
        "excl_no_ctrl_tree",
        "excl_no_caliper_ctrl_180",
        "surviving_pairs_total",
        "surviving_pairs_short",
        "surviving_pairs_long",
        "matched_groups_before_cap_short",
        "matched_groups_before_cap_long",
        "final_groups_per_dir",
        "final_groups_total",
        "support_loss_vs_10",
        "unique_touched_paths",
        "unique_ctrl_paths",
        "reused_touched_pairs",
        "reused_ctrl_pairs",
        "cross_arm_shared_touched_paths",
        "within_group_shared_any_path",
        "hist_missing_pairs",
    ]
    funnel_df = pd.DataFrame([f for r in results for f in r["funnel"]])[funnel_cols]
    groups_df = pd.DataFrame([g for r in results for g in r["groups"]])
    audit_df = pd.DataFrame([a for r in results for a in r["audit_map"]])

    manifest_df.to_csv(out_dir / "placebo47_git_manifest.csv", index=False)
    funnel_df.to_csv(out_dir / "placebo47_funnel.csv", index=False)
    groups_df.to_csv(out_dir / "placebo47_groups.csv", index=False)

    audit_df.to_csv(audit_dir / "placebo47_audit_map.csv", index=False)
    shallow_audit = {
        r["repo"]: {
            "cohort": r["cohort"],
            "head_sha": r["manifest"]["head_sha"],
            "is_shallow": bool(r["manifest"]["is_shallow"]),
            "shallow_boundaries": r["shallow_boundaries"],
        }
        for r in results
    }
    (audit_dir / "placebo47_shallow_boundaries.json").write_text(
        json.dumps(shallow_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )

    print(
        f"\nCompleted {len(results)} repos -> {len(groups_df)} matched groups "
        f"({int((manifest_df['final_groups_total'] > 0).sum())} supported repos).",
        flush=True,
    )


if __name__ == "__main__":
    main()
