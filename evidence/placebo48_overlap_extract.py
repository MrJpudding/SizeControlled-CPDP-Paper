"""Optional parameterized overlap-flag builder for the v48 placebo commit-reuse audit.

Reads ONLY external read-only audit/pair tables supplied via CLI flags (ZERO
hardcoded local paths, ZERO network access, ZERO Git mutations) and writes a
strictly sanitized index CSV containing ONLY group_id and 0/1 boolean flags
(ZERO commit messages, ZERO SHAs, ZERO file paths, ZERO author identities, ZERO
mapping tables, ZERO machine paths).

Usage (from source/evidence/):
    python -X utf8 -B placebo48_overlap_extract.py \
        --audit-map <path-to-placebo47_audit_map.csv> \
        --h1-pairs <path-to-p2a_holdout_pairs.csv> \
        --h2-pairs <path-to-holdout2_pairs.csv> \
        --out placebo48_overlap_flags.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import pandas as pd

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
H2_BUG_RE = re.compile(
    r"\b(fix|fixes|fixed|bug|defect|error|crash|npe|regression|issue)\b",
    re.IGNORECASE,
)
H2_NON_FUNC_RE = re.compile(
    r"\b(typo|javadoc|docstring|format|lint|flake8|ruff|mypy|black|checkstyle|style|"
    r"import|readme|changelog|bump|release|version|merge|revert|ci|workflow|github|docs?)\b",
    re.IGNORECASE,
)
H1_BUG_INCLUDE_RE = re.compile(
    r"\b(fix|fixes|fixed|fixing|bug|bugfix|defect|npe|nullpointer|null-pointer|"
    r"race|deadlock|leak|crash|overflow|underflow|off-by-one|incorrect|wrong|broken)\b",
    re.IGNORECASE,
)
H1_BUG_EXCLUDE_RE = re.compile(
    r"\b(refactor|format|formatting|checkstyle|spotless|lint|typo|typos|doc|docs|"
    r"javadoc|readme|changelog|chore|bump|deps|dependency|dependencies|ci|workflow|"
    r"github action|merge|revert|release|version|benchmark|test only|add test|fix test)\b",
    re.IGNORECASE,
)

FLAG_COLS = [
    "kw_commit_overlap",
    "nonkw_commit_overlap",
    "any_commit_overlap",
    "both_commit_overlap",
    "kw_exact_path_pair_overlap",
    "nonkw_exact_path_pair_overlap",
    "kw_same_commit_exact_path_pair",
    "nonkw_same_commit_exact_path_pair",
    "any_exact_path_pair_overlap",
]


def norm_repo(value: object) -> str:
    return str(value).strip().lower().replace("/", "__")


def norm_sha(value: object) -> str:
    s = str(value).strip().lower()
    if not SHA40_RE.match(s):
        raise ValueError(f"Expected 40-char hex commit SHA, got length={len(s)}")
    return s


def norm_path(value: object) -> str:
    return str(value).strip().replace("\\", "/")


def build_flags(
    audit_map: pd.DataFrame, h1_pairs: pd.DataFrame, h2_pairs: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    h1 = h1_pairs[["repo", "commit_sha", "commit_subject", "buggy_path", "clean_path"]].copy()
    h1["cohort"] = "H1"
    h2 = h2_pairs[["repo", "commit_sha", "commit_subject", "buggy_path", "clean_path"]].copy()
    h2["cohort"] = "H2"
    hist = pd.concat([h1, h2], ignore_index=True)

    assert len(h1) == 80 and len(h2) == 160 and len(hist) == 240, (len(h1), len(h2))
    assert len(audit_map) == 222 and audit_map["group_id"].is_unique, len(audit_map)

    hist["repo_norm"] = hist["repo"].map(norm_repo)
    hist["sha_norm"] = hist["commit_sha"].map(norm_sha)
    hist["bp_norm"] = hist["buggy_path"].map(norm_path)
    hist["cp_norm"] = hist["clean_path"].map(norm_path)

    am = audit_map.copy()
    am["repo_norm"] = am["repo"].map(norm_repo)
    am["kw_sha_norm"] = am["kw_commit_sha"].map(norm_sha)
    am["nonkw_sha_norm"] = am["nonkw_commit_sha"].map(norm_sha)
    am["kw_tp_norm"] = am["kw_touched_path"].map(norm_path)
    am["kw_cp_norm"] = am["kw_ctrl_path"].map(norm_path)
    am["nonkw_tp_norm"] = am["nonkw_touched_path"].map(norm_path)
    am["nonkw_cp_norm"] = am["nonkw_ctrl_path"].map(norm_path)

    assert set(hist["repo_norm"]) == set(am["repo_norm"]), "Normalized repo sets differ"
    assert hist["repo_norm"].nunique() == 24

    sha_set = set(hist["sha_norm"])
    dual_set = set(zip(hist["repo_norm"], hist["sha_norm"]))
    hist_by_dual = hist.groupby(["repo_norm", "sha_norm"]).agg(list).to_dict("index")

    hist_ord_pp = set(zip(hist["repo_norm"], hist["bp_norm"], hist["cp_norm"]))
    hist_rev_pp = set(zip(hist["repo_norm"], hist["cp_norm"], hist["bp_norm"]))
    hist_unord_pp = {
        (r, tuple(sorted((b, c)))) for r, b, c in hist_ord_pp
    }
    hist_sc_ord_pp = set(
        zip(hist["repo_norm"], hist["sha_norm"], hist["bp_norm"], hist["cp_norm"])
    )
    hist_sc_unord_pp = {
        (r, s, tuple(sorted((b, c)))) for r, s, b, c in hist_sc_ord_pp
    }

    rows: list[dict[str, object]] = []
    sha_only_mismatch = 0
    reversed_pp_hits = 0
    unord_pp_mismatch = 0
    sc_unord_pp_mismatch = 0
    cross_cohort_hits = 0
    nonkw_h1_regex_explained = 0

    for r in am.itertuples(index=False):
        kw_sha_only = r.kw_sha_norm in sha_set
        nk_sha_only = r.nonkw_sha_norm in sha_set
        kw_dual = (r.repo_norm, r.kw_sha_norm) in dual_set
        nk_dual = (r.repo_norm, r.nonkw_sha_norm) in dual_set
        if kw_sha_only != kw_dual or nk_sha_only != nk_dual:
            sha_only_mismatch += 1

        if kw_dual:
            if any(c != r.cohort for c in hist_by_dual[(r.repo_norm, r.kw_sha_norm)]["cohort"]):
                cross_cohort_hits += 1
        if nk_dual:
            info = hist_by_dual[(r.repo_norm, r.nonkw_sha_norm)]
            if any(c != r.cohort for c in info["cohort"]):
                cross_cohort_hits += 1
            # Verify whether differing H1 vs H2 keyword regex explains the nonkw overlap
            subj = str(info["commit_subject"][0])
            if (
                info["cohort"][0] == "H1"
                and bool(H1_BUG_INCLUDE_RE.search(subj))
                and not bool(H1_BUG_EXCLUDE_RE.search(subj))
                and not bool(H2_BUG_RE.search(subj))
                and not bool(H2_NON_FUNC_RE.search(subj))
            ):
                nonkw_h1_regex_explained += 1

        kw_ord = (r.repo_norm, r.kw_tp_norm, r.kw_cp_norm) in hist_ord_pp
        nk_ord = (r.repo_norm, r.nonkw_tp_norm, r.nonkw_cp_norm) in hist_ord_pp
        kw_unord = (r.repo_norm, tuple(sorted((r.kw_tp_norm, r.kw_cp_norm)))) in hist_unord_pp
        nk_unord = (r.repo_norm, tuple(sorted((r.nonkw_tp_norm, r.nonkw_cp_norm)))) in hist_unord_pp
        if kw_ord != kw_unord or nk_ord != nk_unord:
            unord_pp_mismatch += 1
        if (r.repo_norm, r.kw_tp_norm, r.kw_cp_norm) in hist_rev_pp:
            reversed_pp_hits += 1
        if (r.repo_norm, r.nonkw_tp_norm, r.nonkw_cp_norm) in hist_rev_pp:
            reversed_pp_hits += 1

        kw_sc_ord = (r.repo_norm, r.kw_sha_norm, r.kw_tp_norm, r.kw_cp_norm) in hist_sc_ord_pp
        nk_sc_ord = (r.repo_norm, r.nonkw_sha_norm, r.nonkw_tp_norm, r.nonkw_cp_norm) in hist_sc_ord_pp
        kw_sc_unord = (
            r.repo_norm,
            r.kw_sha_norm,
            tuple(sorted((r.kw_tp_norm, r.kw_cp_norm))),
        ) in hist_sc_unord_pp
        nk_sc_unord = (
            r.repo_norm,
            r.nonkw_sha_norm,
            tuple(sorted((r.nonkw_tp_norm, r.nonkw_cp_norm))),
        ) in hist_sc_unord_pp
        if kw_sc_ord != kw_sc_unord or nk_sc_ord != nk_sc_unord:
            sc_unord_pp_mismatch += 1

        rows.append(
            {
                "group_id": str(r.group_id),
                "kw_commit_overlap": int(kw_dual),
                "nonkw_commit_overlap": int(nk_dual),
                "any_commit_overlap": int(kw_dual or nk_dual),
                "both_commit_overlap": int(kw_dual and nk_dual),
                "kw_exact_path_pair_overlap": int(kw_ord),
                "nonkw_exact_path_pair_overlap": int(nk_ord),
                "kw_same_commit_exact_path_pair": int(kw_sc_ord),
                "nonkw_same_commit_exact_path_pair": int(nk_sc_ord),
                "any_exact_path_pair_overlap": int(kw_ord or nk_ord),
            }
        )

    assert sha_only_mismatch == 0, f"Dual-key vs SHA-only mismatch: {sha_only_mismatch}"
    assert reversed_pp_hits == 0, f"Unexpected reversed path-pair hits: {reversed_pp_hits}"
    assert unord_pp_mismatch == 0 and sc_unord_pp_mismatch == 0
    assert cross_cohort_hits == 0, f"Unexpected cross-cohort hits: {cross_cohort_hits}"

    out_df = pd.DataFrame(rows, columns=["group_id", *FLAG_COLS])
    stats = {
        "n_groups": len(out_df),
        "sha_only_mismatch": sha_only_mismatch,
        "reversed_pp_hits": reversed_pp_hits,
        "cross_cohort_hits": cross_cohort_hits,
        "kw_commit_overlap": int(out_df["kw_commit_overlap"].sum()),
        "nonkw_commit_overlap": int(out_df["nonkw_commit_overlap"].sum()),
        "any_commit_overlap": int(out_df["any_commit_overlap"].sum()),
        "both_commit_overlap": int(out_df["both_commit_overlap"].sum()),
        "nonkw_h1_regex_explained": nonkw_h1_regex_explained,
        "kw_exact_path_pair_overlap": int(out_df["kw_exact_path_pair_overlap"].sum()),
        "nonkw_exact_path_pair_overlap": int(out_df["nonkw_exact_path_pair_overlap"].sum()),
        "kw_same_commit_exact_path_pair": int(out_df["kw_same_commit_exact_path_pair"].sum()),
        "nonkw_same_commit_exact_path_pair": int(out_df["nonkw_same_commit_exact_path_pair"].sum()),
        "any_exact_path_pair_overlap": int(out_df["any_exact_path_pair_overlap"].sum()),
    }
    return out_df, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-map", type=Path, required=True, help="External placebo47_audit_map.csv")
    parser.add_argument("--h1-pairs", type=Path, required=True, help="External Holdout-1 pairs CSV")
    parser.add_argument("--h2-pairs", type=Path, required=True, help="External Holdout-2 pairs CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "placebo48_overlap_flags.csv",
        help="Destination sanitized boolean-flag CSV.",
    )
    parser.add_argument(
        "--verify-bundled",
        type=Path,
        default=None,
        help="Optional bundled flags CSV to check for exact byte-for-byte agreement.",
    )
    args = parser.parse_args()

    audit_map = pd.read_csv(args.audit_map)
    h1_pairs = pd.read_csv(args.h1_pairs)
    h2_pairs = pd.read_csv(args.h2_pairs)

    out_df, stats = build_flags(audit_map, h1_pairs, h2_pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    if args.verify_bundled is not None:
        bundled = args.verify_bundled.read_text(encoding="utf-8-sig")
        rebuilt = args.out.read_text(encoding="utf-8-sig")
        assert bundled == rebuilt, "Rebuilt overlap flags differ from bundled CSV"

    print(
        "Built sanitized overlap flags "
        f"(groups={stats['n_groups']}, commit_touches={stats['kw_commit_overlap']+stats['nonkw_commit_overlap']}/444 "
        f"[kw={stats['kw_commit_overlap']}, nonkw={stats['nonkw_commit_overlap']}, both={stats['both_commit_overlap']}, "
        f"any_groups={stats['any_commit_overlap']}], sha_only_mismatch={stats['sha_only_mismatch']}, "
        f"nonkw_h1_regex_explained={stats['nonkw_h1_regex_explained']}, "
        f"exact_path_pairs={stats['kw_exact_path_pair_overlap']+stats['nonkw_exact_path_pair_overlap']} "
        f"[kw={stats['kw_exact_path_pair_overlap']}, nonkw={stats['nonkw_exact_path_pair_overlap']}, "
        f"groups={stats['any_exact_path_pair_overlap']}], "
        f"same_commit_exact_path_pairs={stats['kw_same_commit_exact_path_pair']+stats['nonkw_same_commit_exact_path_pair']})."
    )


if __name__ == "__main__":
    main()
