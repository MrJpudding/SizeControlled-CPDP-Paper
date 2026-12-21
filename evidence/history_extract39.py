"""Optional external Git visible-history extraction script for history39_counts.csv (v39).

Extracts post-hoc visible-history aggregate counts for all 240 external modern
pairs (80 Holdout-1 + 160 Holdout-2 across 24 repositories) from optional
external raw builder pair tables and local Git repository caches.

Protocol details:
- Starts from each candidate fix commit's actual first parent
  (`git rev-parse <commit_sha>^1 == parent_sha`).
- Retains only non-merge commits reachable from `parent_sha`
  (`git rev-list --timestamp <parent_sha>`).
- Evaluates literal file paths without rename following via
  `git log --full-history --no-merges --no-renames --no-ext-diff --numstat`.
- Uses committer timestamps over the half-open window `(parent_ts - 365d, parent_ts]`:
  * `commits`: non-merge commit count touching the literal path in `(t - 365d, t]`.
  * `churn`: total added + deleted lines across those commits.
  * `authors`: count of distinct lowercased raw author email strings in those
    commits (raw emails are NOT unique people and never leave memory).
  * `recent90`: subset of those commits in `(t - 90d, t]`.
  * `lag30`: subset of those commits in `(t - 365d, t - 30d]`.
- Records local shallow-clone coverage flags:
  * `shallow_inside`: count of shallow boundary commits reachable from
    `parent_sha` with timestamp `> t - 365d`.
  * `older`: `1` if at least one reachable ancestor has timestamp `<= t - 365d`,
    else `0`.
  This script inspects visible local Git history only and cannot certify
  complete unshallow repository histories.
- Records `builder_buggy` and `builder_clean` from the original builder tables'
  `commits_12m_parent_buggy`/`commits_12m_parent_clean` columns for provenance
  auditing ONLY. Those initial builder values differ from the paper's locked
  baseline (`cb`/`cc`) on 0 Holdout-1 + 34 Holdout-2 pairs (6 Holdout-2 win
  changes after post-access harmonization) and MUST NEVER replace the locked
  paper baseline.

No local Git caches, raw builder pair tables, author emails, or hardcoded local
paths are bundled.

Usage (from source/evidence/):
    python -X utf8 -B history_extract39.py \\
        --h1-pairs <holdout1_raw_pairs.csv> --h1-cache <holdout1_git_cache_dir> \\
        --h2-pairs <holdout2_raw_pairs.csv> --h2-cache <holdout2_git_cache_dir>

Add --out <path.csv> to write a regenerated CSV elsewhere, or keep the default
verification against bundled history39_counts.csv (pass --no-verify-bundled to
skip comparison).
"""
from __future__ import annotations

import argparse
import os
import subprocess as sp
from pathlib import Path
import pandas as pd


def run_git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    out = sp.check_output(
        ["git", "--no-optional-locks", "--no-lazy-fetch", "-C", str(repo), *args],
        env=env,
    )
    return out.decode("utf8", "replace")


def extract_all(
    h1_pairs: Path, h1_cache: Path, h2_pairs: Path, h2_cache: Path
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cohort, fn, cache in [
        ("H1", h1_pairs, h1_cache),
        ("H2", h2_pairs, h2_cache),
    ]:
        df = pd.read_csv(fn)
        for name, g in df.groupby("repo"):
            repo = cache / name
            if not repo.is_dir():
                raise FileNotFoundError(f"Missing local Git cache directory: {name}")
            paths = set(g["buggy_path"]) | set(g["clean_path"])
            events: dict[str, list[tuple[str, int, str, int]]] = {p: [] for p in paths}
            hist = run_git(
                repo,
                "log",
                "--full-history",
                "--no-merges",
                "--no-renames",
                "--no-ext-diff",
                "--format=@@%H %ct %ae",
                "--numstat",
                *g["parent_sha"].unique(),
                "--",
                *sorted(paths),
            )
            sha = ""
            ts = 0
            author = ""
            for line in hist.splitlines():
                if line.startswith("@@"):
                    sha, ts_s, author = line[2:].split(" ", 2)
                    ts = int(ts_s)
                    author = author.lower()
                elif line.count("\t") >= 2:
                    a, b, p = line.split("\t", 2)
                    if p in paths:
                        assert a.isdigit() and b.isdigit(), f"Non-numeric numstat on {name}:{p}"
                        events[p].append((sha, ts, author, int(a) + int(b)))

            shallow = Path(
                run_git(repo, "rev-parse", "--path-format=absolute", "--git-path", "shallow").strip()
            )
            boundary = set(shallow.read_text(encoding="utf8").splitlines()) if shallow.exists() else set()

            for r in g.itertuples(index=False):
                assert run_git(repo, "rev-parse", r.commit_sha + "^1").strip() == r.parent_sha
                anc = {
                    x.split()[1]: int(x.split()[0])
                    for x in run_git(repo, "rev-list", "--timestamp", r.parent_sha).splitlines()
                }
                t = anc[r.parent_sha]
                if cohort == "H1":
                    assert t == int(r.T_p)
                lower = t - 365 * 86400
                rec: dict[str, object] = {
                    "pair_id": r.pair_id,
                    "repo": name,
                    "cohort": cohort,
                    "parent_ts": t,
                    "shallow_inside": sum(anc[k] > lower for k in boundary & anc.keys()),
                    "older": int(min(anc.values()) <= lower),
                }
                for side in ("buggy", "clean"):
                    ev = [
                        e
                        for e in events[getattr(r, side + "_path")]
                        if e[0] in anc and lower < e[1] <= t
                    ]
                    metrics = {
                        "commits": len(ev),
                        "churn": sum(e[3] for e in ev),
                        "authors": len({e[2] for e in ev}),
                        "recent90": sum(e[1] > t - 90 * 86400 for e in ev),
                        "lag30": sum(e[1] <= t - 30 * 86400 for e in ev),
                        "builder": int(getattr(r, "commits_12m_parent_" + side)),
                    }
                    for key, val in metrics.items():
                        rec[f"{key}_{side}"] = val
                rows.append(rec)
            print(name, len(rows), flush=True)
    assert len(rows) == 240, f"Expected 240 rows, got {len(rows)}"
    return pd.DataFrame(rows)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h1-pairs", type=Path, required=True, help="Optional raw Holdout-1 builder pairs CSV.")
    parser.add_argument("--h1-cache", type=Path, required=True, help="Optional local Git cache directory for Holdout-1.")
    parser.add_argument("--h2-pairs", type=Path, required=True, help="Optional raw Holdout-2 builder pairs CSV.")
    parser.add_argument("--h2-cache", type=Path, required=True, help="Optional local Git cache directory for Holdout-2.")
    parser.add_argument(
        "--bundled",
        type=Path,
        default=here / "history39_counts.csv",
        help="Bundled anonymous aggregate counts CSV to verify against.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional output CSV path.")
    parser.add_argument(
        "--no-verify-bundled",
        action="store_true",
        help="Skip exact comparison against bundled history39_counts.csv.",
    )
    args = parser.parse_args()

    out_df = extract_all(
        args.h1_pairs.resolve(),
        args.h1_cache.resolve(),
        args.h2_pairs.resolve(),
        args.h2_cache.resolve(),
    )

    if not args.no_verify_bundled:
        bundled = pd.read_csv(args.bundled.resolve())
        pd.testing.assert_frame_equal(out_df, bundled, check_exact=True)
        print("Verified exact agreement with bundled history39_counts.csv (240 pairs, 24 repos).")

    if args.out is not None:
        dest = args.out.resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(dest, index=False)
        print(f"Wrote {len(out_df)} rows -> {dest}")


if __name__ == "__main__":
    main()
