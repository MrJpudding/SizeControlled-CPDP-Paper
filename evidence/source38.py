"""Post-hoc source-parent weighting and uniform single-source sensitivity audit (v38).

POST-HOC PROTOCOL SPECIFICATION (recorded prior to production generation):
- Status: Post-hoc offline sensitivity audit on the four locally refitted transfer
  rules (HDP_PCA, HDP_CORAL, HDP_KS_Nam, HDP_Random_SignFlip_LR) across all 75
  legacy targets (39 corrected target parents, 15,428 frozen assigned pairs in C,
  2,916 valid cross-family, cross-parent directed edges per method). Not
  pre-registered, non-causal, and does not replace primary 39-parent historical
  results (Table IX / legacy_28methods_39parents_2916edges.csv).
- Inputs and extraction provenance:
  Reads the bundled compact anonymous double-precision archive source_ranks38.npz
  (exact float64 matched-pair endpoint per-source percentile ranks in original
  refit25.py storage order across all 15,428 frozen pairs and 2,916 valid edges
  per method), validated against source_ranks38_check.csv (which records external
  75-file refit cache SHA-256 digests and 0.0 max full-module diffs against
  additional25.npz), additional25.npz, panel25_releases.csv, panel25_counts.csv,
  stage1_matched_pairs_detail.csv, p0_4_rerun_manifest_sha256.json,
  p0a_project_method_metrics.csv, affected_4targets_before_after.csv, and
  legacy_28methods_39parents_2916edges.csv.
- Integrity checks (offline, all 75 targets x 4 methods):
  1. Verify exact 2,916 cross-family, cross-parent directed edges per method,
     0 same-family edges, 0 same-parent edges, exact per-target valid source set
     and source-parent count matching corrected_parent_mapping, exact 15,428 pair
     count, finite float64 values in [0, 1], and half-integer percentile-rank
     structure (max |2 * n_modules * rank - round(2 * n_modules * rank)| < 1e-10).
  2. Verify Baseline (sequential refit25 accumulation over original source storage
     order, divided by |S(t)|) reproduces additional25.npz bit-for-bit on all
     123,424 pair endpoints (max abs diff == 0.0) and reproduces panel25_releases.csv
     paired accuracy C on all 300 method-target cells (max abs diff == 0.0).
  3. Explicitly audit drift between v25-refit Baseline and the historical archive
     (legacy_28methods_39parents_2916edges.csv + per-target archive), preserving
     and reporting the 3/300 historical release discrepancies (PCA@PROMISE/redktor
     -1.0 win -> -0.1068 pp on 39 parents; CORAL@PROMISE/prop-1 +0.5 and prop-5
     -0.5 -> -0.000087 pp on 39 parents; KS Nam and SignFlip LR 0.0 pp).
  4. Independently cross-check all 75 targets x 4 methods via a pure-Python loop
     (Baseline, Control A, Control B, and exact integer rank-sum comparisons).
- Three source-side regimes (all using target-side equal-release-within-target-parent
  then equal-target-parent aggregation across 39 target parents, matching C,
  half-credit for ties):
  * Baseline (Equal-source-release rank ensemble): accumulate per-source percentile
    ranks in original refit25 storage order across all eligible source releases
    s in S(t), divide by |S(t)|, then score matching C.
  * Control A (Equal-source-parent rank ensemble): first average per-source
    percentile ranks equally across eligible source releases within each eligible
    source parent p_s in P_s(t), then average those parent-level rank vectors
    equally across all eligible source parents P_s(t), then score matching C.
    (Because all 12 multi-release source parents belong to PROMISE -- 11 purely
    PROMISE parents plus apache_lucene -- Control A has algebraically identical
    weights to Baseline on all 50 PROMISE targets and reweights only the 25
    non-PROMISE targets.)
  * Control B (Uniform random single-source expected accuracy): score matching C
    separately for each single eligible source release s in S(t) (half-credit for
    ties), then average single-source paired accuracy equally across all s in S(t).
    This equals the expected matched accuracy of drawing one legal source release
    uniformly at random (NOT oracle/best-source selection and NOT rank ensembling),
    explicitly separating source-side averaging over S(t) from target-side
    release-then-parent aggregation over the 39 target parents.
- Floating-point near-zero and theoretical exact-tie policy:
  * Exact scaled-integer arithmetic (2 * n_modules * rank; LCM-60 integer weights
    for Control A since every source parent has 1..6 releases) identifies every
    mathematically exact tie across all 61,712 pair-method evaluations:
    - All-source-identical pairs (pos == neg on every source): PCA 538, CORAL 999,
      KS Nam 669, SignFlip LR 539.
    - Non-all-source-identical mathematically equal weighted rank-sum pairs:
      exactly 1 pair across all 4 methods (HDP_CORAL on PROMISE/xalan-2.5,
      pair xalan-2.5_P0211, n_modules=798, exact integer rank sums both 17,118
      in 1/798 units across 25 single-release source parents).
    - Minimum true nonzero gap across all non-tie pairs: >= 1.74e-6 (Baseline and
      Control A) and >= 4.35e-5 (Control B) -- >10^6 times larger than 1e-12.
  * Primary scoring policy: treat |diff| <= 1e-12 as a tie (0.5 credit), verified
    100% identical to exact scaled-integer arithmetic across all 4 methods x 15,428
    pairs in Baseline and Control A, 100% identical to strict == 0.0 in Baseline
    and Control B, and order-invariant across all 300 method-target cells.
  * Sensitivity check: naive strict == 0.0 under ASCII-sorted parent order
    (putting apache_lucene last instead of 3rd) or reversed Baseline order turns
    that single CORAL theoretical tie into -1.11e-16 (-1 ULP), shifting
    PROMISE/xalan-2.5 by -0.5/282 = -0.001773 and 39-parent CORAL by -0.001137 pp
    (zero change at 4-decimal / 2-decimal reporting), and 0.000000 pp for PCA,
    KS Nam, and SignFlip LR.
- Uncertainty and interpretive limits:
  * Report 39-parent equal-parent means and unadjusted paired 39-parent bootstrap
    95% CIs (50,000 replicates, seed 42, rng.choice with replacement) for all 3
    regimes and both paired contrasts (Control A - Baseline, Control B - Baseline).
  * Retain fallback limits (KS Nam triggers fallback on 1,937/2,916 edges; PCA,
    CORAL, and SignFlip LR record 0/2,916). These per-source percentile ranks
    (not raw unranked predictions) evaluate only the four locally refitted harness
    implementations and neither reproduce native published single-source protocols
    nor represent all 28 archived entries.

Standalone, deterministic, read-only over bundled inputs.
Run from source/evidence/:
    python -X utf8 -B source38.py

Inputs (read-only):
  - source_ranks38.npz
  - source_ranks38_check.csv
  - additional25.npz
  - panel25_releases.csv
  - panel25_counts.csv
  - inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv
  - inputs/r/01_sealed_legacy_and_core/reconstruct_p0/p0a_project_method_metrics.csv
  - inputs/p04/affected_4targets_before_after.csv
  - inputs/p04/legacy_28methods_39parents_2916edges.csv
  - inputs/p04/p0_4_rerun_manifest_sha256.json

Outputs:
  - source38_releases.csv
  - source38_summary.csv
  - ../generated/source38.tex
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
REPS = 50000
TIE_EPS = 1e-12
LCM_WEIGHT = 60  # lcm(1, 2, 3, 4, 5, 6) = 60 covers all valid source-parent release counts

METHODS = [
    ("HDP_PCA", "PCA"),
    ("HDP_CORAL", "CORAL"),
    ("HDP_KS_Nam", "KS"),
    ("HDP_Random_SignFlip_LR", "Sign flip"),
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def boot_ci(values: np.ndarray, seed: int = SEED, reps: int = REPS) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    means = np.random.default_rng(seed).choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def score_diff(diff: np.ndarray, eps: float = 0.0) -> tuple[float, int]:
    if eps == 0.0:
        ties = int((diff == 0.0).sum())
        wins = int((diff > 0.0).sum())
    else:
        ties = int((np.abs(diff) <= eps).sum())
        wins = int((diff > eps).sum())
    return float((wins + 0.5 * ties) / len(diff)), ties


def verify_pure_python_target(
    pos_mat: np.ndarray,
    neg_mat: np.ndarray,
    srcs: list[str],
    pm: dict[str, str],
    n_modules: int,
    base_acc: float,
    ctrlA_acc: float,
    ctrlB_acc: float,
) -> None:
    """Independent pure-Python verification of Baseline, Control A, Control B, and exact ties."""
    n_src, m_pairs = pos_mat.shape
    p_list = pos_mat.tolist()
    n_list = neg_mat.tolist()
    scale = 2 * n_modules

    # Exact integer Baseline & float Baseline (refit25 storage order)
    b_wins = 0.0
    for j in range(m_pairs):
        sp = 0.0
        sn = 0.0
        ip = 0
        in_ = 0
        for i in range(n_src):
            vp = p_list[i][j]
            vn = n_list[i][j]
            sp += vp
            sn += vn
            ip += round(vp * scale)
            in_ += round(vn * scale)
        d_f = (sp / n_src) - (sn / n_src)
        d_i = ip - in_
        assert (abs(d_f) <= TIE_EPS) == (d_i == 0), f"Exact vs tol mismatch (Base) pair {j}: {d_f}, {d_i}"
        if d_i > 0:
            assert d_f > TIE_EPS
            b_wins += 1.0
        elif d_i == 0:
            b_wins += 0.5
        else:
            assert d_f < -TIE_EPS
    assert abs(b_wins / m_pairs - base_acc) < 1e-15

    # Exact integer Control A (LCM-60 weights) & float Control A
    sp_groups: dict[str, list[int]] = {}
    for i, s in enumerate(srcs):
        sp_groups.setdefault(pm[s], []).append(i)
    sp_keys = sorted(sp_groups.keys())
    n_sp = len(sp_keys)
    a_wins = 0.0
    for j in range(m_pairs):
        sum_par_p = 0.0
        sum_par_n = 0.0
        int_diff = 0
        for sp in sp_keys:
            idxs = sp_groups[sp]
            k_len = len(idxs)
            assert LCM_WEIGHT % k_len == 0
            w = LCM_WEIGHT // k_len
            gp = sum(p_list[i][j] for i in idxs)
            gn = sum(n_list[i][j] for i in idxs)
            sum_par_p += gp / k_len
            sum_par_n += gn / k_len
            int_diff += w * (
                sum(round(p_list[i][j] * scale) for i in idxs)
                - sum(round(n_list[i][j] * scale) for i in idxs)
            )
        d_f = (sum_par_p / n_sp) - (sum_par_n / n_sp)
        assert (abs(d_f) <= TIE_EPS) == (int_diff == 0), (
            f"Exact vs tol mismatch (CtrlA) pair {j}: {d_f}, {int_diff}"
        )
        if int_diff > 0:
            assert d_f > TIE_EPS
            a_wins += 1.0
        elif int_diff == 0:
            a_wins += 0.5
        else:
            assert d_f < -TIE_EPS
    assert abs(a_wins / m_pairs - ctrlA_acc) < 1e-15

    # Control B: single-source score first, then equal-source-release mean
    s_acc_total = 0.0
    for i in range(n_src):
        w_i = 0.0
        row_p = p_list[i]
        row_n = n_list[i]
        for j in range(m_pairs):
            d_ij = row_p[j] - row_n[j]
            if d_ij > 0.0:
                w_i += 1.0
            elif d_ij == 0.0:
                w_i += 0.5
        s_acc_total += w_i / m_pairs
    assert abs((s_acc_total / n_src) - ctrlB_acc) < 1e-15


def build_tex_table(sum_df: pd.DataFrame, out_path: Path) -> None:
    """Write compact publication-ready LaTeX table generated/source38.tex."""
    lines = [
        r"\begin{table*}[!t]\centering",
        r"\caption{Post-hoc source-parent weighting and uniform single-source sensitivity across four refitted transfer rules (75 targets, 39 parents, 2,916 edges).}",
        r"\label{t:source38}\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
        r"Rule & Baseline (Eq.\ src.\ rel.) & Ctrl A (Eq.\ src.\ par.) & A ${}-{}$ Base (pp) & Ctrl B (Unif.\ single src.) & B ${}-{}$ Base (pp) & Refit ${}-{}$ Hist.\\\midrule",
    ]
    for r in sum_df.itertuples(index=False):
        lbl = f"{r.label}$^{{\\ast}}$" if int(r.n_fallbacks) > 0 else str(r.label)
        drift_pp = 100.0 * float(r.base_minus_hist_39)
        if abs(drift_pp) < 1e-12:
            drift_s = "0.00"
        elif abs(drift_pp) < 0.005:
            drift_s = r"$-0.00^{\dagger}$"
        else:
            drift_s = f"{drift_pp:+.2f}"
        lines.append(
            f"{lbl} & "
            f"{r.base_39:.4f} [{r.base_ci_lo:.4f}, {r.base_ci_hi:.4f}] & "
            f"{r.ctrlA_39:.4f} [{r.ctrlA_ci_lo:.4f}, {r.ctrlA_ci_hi:.4f}] & "
            f"{100*r.ctrlA_minus_base_39:+.2f} [{100*r.ctrlA_minus_base_ci_lo:+.2f}, {100*r.ctrlA_minus_base_ci_hi:+.2f}] & "
            f"{r.ctrlB_39:.4f} [{r.ctrlB_ci_lo:.4f}, {r.ctrlB_ci_hi:.4f}] & "
            f"{100*r.ctrlB_minus_base_39:+.2f} [{100*r.ctrlB_minus_base_ci_lo:+.2f}, {100*r.ctrlB_minus_base_ci_hi:+.2f}] & "
            f"{drift_s}\\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}",
        r"\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize "
        r"Post-hoc sensitivity on matched-pair endpoint per-source percentile ranks across the four locally refitted transfer rules (15,428 pairs in $C$, half-credit ties, equal-release target-parent means across 39 target parents; unadjusted paired 39-parent bootstrap 95\% CIs, 50,000 replicates, seed 42). "
        r"Baseline averages per-source ranks equally across eligible cross-family, cross-parent source releases (reproducing Table~\ref{t:panel25}'s $C$); Ctrl A averages equally within each source parent before averaging source parents (identical to Baseline on all 50 PROMISE targets); Ctrl B scores each eligible source release first and averages win rates equally per target (expected accuracy of one uniformly drawn legal source, not oracle selection). "
        r"Theoretical ties are verified via exact scaled-integer rank sums, matching floating-point tolerance $|{\Delta}\mathrm{rank}|\le 10^{-12}$ on all evaluations. "
        r"Refit ${}-{}$ Hist.\ (pp) gives Baseline minus Table~\ref{t:legacy} ($^{\dagger}$CORAL $-0.0001$ pp; historical tables untouched); $^{\ast}$KS triggers its fallback on 1,937/2,916 edges (other three: 0). "
        r"Evaluates archived harness percentile ranks only; neither reproduces native published algorithms nor implies equivalence where intervals cross zero.\end{minipage}",
        r"\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf8")


def main() -> None:
    ev = Path(__file__).resolve().parent

    pm: dict[str, str] = json.loads(
        (ev / "inputs/p04/p0_4_rerun_manifest_sha256.json").read_text(encoding="utf8")
    )["corrected_parent_mapping"]
    assert len(pm) == 75 and len(set(pm.values())) == 39
    targets = sorted(pm.keys())

    pairs = read_csv(ev / "inputs/r/01_sealed_legacy_and_core/results_v15/stage1_matched_pairs_detail.csv")
    assert len(pairs) == 15428
    pair_groups = {
        f"{fam}/{prj}": g.reset_index(drop=True)
        for (fam, prj), g in pairs.groupby(["family", "project"], sort=True)
    }
    assert sorted(pair_groups.keys()) == targets

    add25 = np.load(ev / "additional25.npz")
    sr = np.load(ev / "source_ranks38.npz")
    chk = read_csv(ev / "source_ranks38_check.csv").set_index("target")
    p25_rel = read_csv(ev / "panel25_releases.csv").set_index(["target", "method"])
    p25_cnt = read_csv(ev / "panel25_counts.csv")
    p25_cnt["target"] = p25_cnt["family"] + "/" + p25_cnt["project"]
    p25_cnt = p25_cnt.set_index(["target", "model"])

    # Historical archive reference (exact same source as panel25.py & legacy.tex)
    core = read_csv(ev / "inputs/r/01_sealed_legacy_and_core/reconstruct_p0/p0a_project_method_metrics.csv")
    core["target"] = core["family"] + "/" + core["project"]
    hist_rel = core.set_index(["target", "model"])["auc_paired"].to_dict()
    for r in read_csv(ev / "inputs/p04/affected_4targets_before_after.csv").itertuples(index=False):
        hist_rel[(r.target, r.method)] = float(r.after_paired)
    leg = read_csv(ev / "inputs/p04/legacy_28methods_39parents_2916edges.csv").set_index("method")

    method_keys = [m for m, _ in METHODS]
    method_labels = dict(METHODS)
    assert list(sr["__methods__"]) == method_keys
    assert len(chk) == 75 and int(chk["pairs"].sum()) == 15428 and int(chk["valid_edges_per_method"].sum()) == 2916

    max_halfint_dev = 0.0
    total_edges = {m: 0 for m in method_keys}
    rel_rows: list[dict[str, object]] = []

    for t in targets:
        fam, _ = t.split("/", 1)
        g = pair_groups[t]
        h = g["pos_row_idx"].to_numpy(dtype=np.int64)
        u = g["neg_row_idx"].to_numpy(dtype=np.int64)
        m_pairs = int(len(h))
        n_modules = int(len(add25[f"{t}/y"].ravel()))
        assert n_modules == int(chk.loc[t, "n_modules"])
        assert m_pairs == int(chk.loc[t, "pairs"])

        srcs = [str(s) for s in sr[f"{t}/sources"].tolist()]
        ranks = sr[f"{t}/ranks"]
        assert ranks.dtype == np.float64
        n_src = len(srcs)
        assert ranks.shape == (len(method_keys), n_src, 2, m_pairs)

        expected_sources = {s for s in targets if s.split("/", 1)[0] != fam and pm[s] != pm[t]}
        assert len(srcs) == len(set(srcs))
        assert set(srcs) == expected_sources
        assert all(s.split("/", 1)[0] != fam and pm[s] != pm[t] for s in srcs)
        assert n_src == int(chk.loc[t, "valid_edges_per_method"])

        # Source-parent grouping (both first-appearance and ASCII-sorted order)
        sp_first: dict[str, list[int]] = {}
        for si, s in enumerate(srcs):
            sp_first.setdefault(pm[s], []).append(si)
        sp_sorted = sorted(sp_first.keys())
        n_sp = len(sp_sorted)
        assert n_sp == int(chk.loc[t, "valid_source_parents"])

        scale = 2 * n_modules
        is_promise_tgt = int(fam == "PROMISE")
        if is_promise_tgt:
            assert n_sp == n_src, f"Expected 1 release per source parent for PROMISE target {t}"

        for mi, m in enumerate(method_keys):
            total_edges[m] += n_src
            pos_mat = ranks[mi, :, 0, :]
            neg_mat = ranks[mi, :, 1, :]
            assert np.isfinite(pos_mat).all() and np.isfinite(neg_mat).all()
            assert float(pos_mat.min()) >= 0.0 and float(pos_mat.max()) <= 1.0
            assert float(neg_mat.min()) >= 0.0 and float(neg_mat.max()) <= 1.0

            # Half-integer percentile rank check: 2 * n_modules * rank is exact integer
            dev_p = float(np.max(np.abs(pos_mat * scale - np.round(pos_mat * scale))))
            dev_n = float(np.max(np.abs(neg_mat * scale - np.round(neg_mat * scale))))
            max_halfint_dev = max(max_halfint_dev, dev_p, dev_n)
            assert max(dev_p, dev_n) < 1e-10, (t, m, dev_p, dev_n)

            ip = np.round(pos_mat * scale).astype(np.int64)
            in_ = np.round(neg_mat * scale).astype(np.int64)
            all_src_eq = np.all(ip == in_, axis=0)
            assert np.array_equal(all_src_eq, np.all(pos_mat == neg_mat, axis=0))

            # 1) Baseline: exact refit25 sequential accumulation order
            acc_p = np.zeros(m_pairs, dtype=np.float64)
            acc_n = np.zeros(m_pairs, dtype=np.float64)
            for si in range(n_src):
                acc_p += pos_mat[si]
                acc_n += neg_mat[si]
            base_p = acc_p / n_src
            base_n = acc_n / n_src

            # Bit-for-bit endpoint cross-check against bundled additional25.npz
            add_vec = add25[f"{t}/{m}"].ravel()
            ep_diff = float(
                max(np.max(np.abs(base_p - add_vec[h])), np.max(np.abs(base_n - add_vec[u])))
            )
            assert ep_diff == 0.0, f"Endpoint mismatch vs additional25.npz on {t}/{m}: {ep_diff}"

            base_d = base_p - base_n
            base_exact_int = ip.sum(axis=0) - in_.sum(axis=0)
            base_C_exact0, base_exact0_ties = score_diff(base_d, 0.0)
            base_C_tol, base_tol_ties = score_diff(base_d, TIE_EPS)
            assert base_C_exact0 == base_C_tol and base_exact0_ties == base_tol_ties
            assert abs(base_C_tol - float(p25_rel.loc[(t, m), "C"])) < 1e-15

            # Reversed-order Baseline sensitivity
            acc_pr = np.zeros(m_pairs, dtype=np.float64)
            acc_nr = np.zeros(m_pairs, dtype=np.float64)
            for si in range(n_src - 1, -1, -1):
                acc_pr += pos_mat[si]
                acc_nr += neg_mat[si]
            base_dr = (acc_pr / n_src) - (acc_nr / n_src)
            base_rev_exact0_C, _ = score_diff(base_dr, 0.0)
            base_rev_tol_C, _ = score_diff(base_dr, TIE_EPS)
            assert base_rev_tol_C == base_C_tol

            base_abs = np.abs(base_d)
            base_near_1e12 = int(((base_abs > 0.0) & (base_abs <= TIE_EPS)).sum())
            base_theory_zero_non_alleq = int(((~all_src_eq) & (base_exact_int == 0)).sum())
            nz_b = base_abs[base_exact_int != 0]
            min_nz_base = float(nz_b.min()) if len(nz_b) else np.nan

            # 2) Control A: equal-release within source parent, then equal across source parents
            par_p_sort = np.array([pos_mat[sp_first[sp]].mean(axis=0) for sp in sp_sorted], dtype=np.float64)
            par_n_sort = np.array([neg_mat[sp_first[sp]].mean(axis=0) for sp in sp_sorted], dtype=np.float64)
            ctrlA_d_sort = par_p_sort.mean(axis=0) - par_n_sort.mean(axis=0)

            par_p_first = np.array([pos_mat[idxs].mean(axis=0) for idxs in sp_first.values()], dtype=np.float64)
            par_n_first = np.array([neg_mat[idxs].mean(axis=0) for idxs in sp_first.values()], dtype=np.float64)
            ctrlA_d_first = par_p_first.mean(axis=0) - par_n_first.mean(axis=0)

            ctrlA_exact_int = np.zeros(m_pairs, dtype=np.int64)
            for sp in sp_sorted:
                idxs = sp_first[sp]
                assert LCM_WEIGHT % len(idxs) == 0
                w = LCM_WEIGHT // len(idxs)
                ctrlA_exact_int += w * (ip[idxs].sum(axis=0) - in_[idxs].sum(axis=0))

            ctrlA_C, ctrlA_tol_ties = score_diff(ctrlA_d_sort, TIE_EPS)
            ctrlA_first_tol_C, _ = score_diff(ctrlA_d_first, TIE_EPS)
            ctrlA_first_exact0_C, _ = score_diff(ctrlA_d_first, 0.0)
            ctrlA_sort_exact0_C, ctrlA_sort_exact0_ties = score_diff(ctrlA_d_sort, 0.0)
            assert ctrlA_C == ctrlA_first_tol_C == ctrlA_first_exact0_C

            # Exact integer check for Control A
            ctrlA_exact_int_C = float(((ctrlA_exact_int > 0).sum() + 0.5 * (ctrlA_exact_int == 0).sum()) / m_pairs)
            assert abs(ctrlA_C - ctrlA_exact_int_C) < 1e-15
            if is_promise_tgt:
                assert abs(ctrlA_C - base_C_tol) < 1e-15

            ca_abs = np.abs(ctrlA_d_sort)
            ctrlA_sort_near_1e12 = int(((ca_abs > 0.0) & (ca_abs <= TIE_EPS)).sum())
            ctrlA_theory_zero_non_alleq = int(((~all_src_eq) & (ctrlA_exact_int == 0)).sum())
            nz_a = ca_abs[ctrlA_exact_int != 0]
            min_nz_ctrlA = float(nz_a.min()) if len(nz_a) else np.nan

            # 3) Control B: score each single source first, then equal-source-release mean
            s_diff = pos_mat - neg_mat
            s_abs = np.abs(s_diff)
            s_wins_exact0 = (s_diff > 0.0).astype(np.float64) + 0.5 * (s_diff == 0.0).astype(np.float64)
            s_wins_tol = (s_diff > TIE_EPS).astype(np.float64) + 0.5 * (s_abs <= TIE_EPS).astype(np.float64)
            ctrlB_C = float(s_wins_exact0.mean(axis=1).mean())
            ctrlB_tol_C = float(s_wins_tol.mean(axis=1).mean())
            assert abs(ctrlB_C - ctrlB_tol_C) < 1e-15

            single_total = int(n_src * m_pairs)
            single_exact0 = int((s_diff == 0.0).sum())
            single_near_1e12 = int(((s_abs > 0.0) & (s_abs <= TIE_EPS)).sum())
            assert single_near_1e12 == 0
            nz_s = s_abs[ip != in_]
            min_nz_single = float(nz_s.min()) if len(nz_s) else np.nan

            # Independent pure-Python verification on all 75 targets x 4 methods
            verify_pure_python_target(
                pos_mat, neg_mat, srcs, pm, n_modules, base_C_tol, ctrlA_C, ctrlB_C
            )

            arch_C = float(hist_rel[(t, m)])
            n_fb = int(p25_cnt.loc[(t, m), "new_fallback"])
            assert int(p25_cnt.loc[(t, m), "new_n"]) == n_src

            rel_rows.append(
                {
                    "target": t,
                    "parent": pm[t],
                    "method": m,
                    "label": method_labels[m],
                    "is_promise_target": is_promise_tgt,
                    "n_modules": n_modules,
                    "n_pairs": m_pairs,
                    "n_src": n_src,
                    "n_src_parents": n_sp,
                    "n_fallbacks": n_fb,
                    "max_abs_pair_endpoint_diff_vs_add25": ep_diff,
                    "archive_C": arch_C,
                    "base_minus_archive_C": base_C_tol - arch_C,
                    "base_C": base_C_tol,
                    "ctrlA_C": ctrlA_C,
                    "ctrlB_C": ctrlB_C,
                    "ctrlA_minus_base": ctrlA_C - base_C_tol,
                    "ctrlB_minus_base": ctrlB_C - base_C_tol,
                    "base_exact0_ties": base_exact0_ties,
                    "base_all_src_eq": int(all_src_eq.sum()),
                    "base_theory_zero_non_alleq": base_theory_zero_non_alleq,
                    "base_near_ties_1e12": base_near_1e12,
                    "ctrlA_tol_ties": ctrlA_tol_ties,
                    "ctrlA_theory_zero_non_alleq": ctrlA_theory_zero_non_alleq,
                    "ctrlA_sort_exact0_ties": ctrlA_sort_exact0_ties,
                    "ctrlA_sort_near_ties_1e12": ctrlA_sort_near_1e12,
                    "ctrlA_sort_exact0_C": ctrlA_sort_exact0_C,
                    "base_rev_exact0_C": base_rev_exact0_C,
                    "single_total_evals": single_total,
                    "single_exact0_ties": single_exact0,
                    "single_near_ties_1e12": single_near_1e12,
                    "min_true_nonzero_base": min_nz_base,
                    "min_true_nonzero_ctrlA": min_nz_ctrlA,
                    "min_true_nonzero_single": min_nz_single,
                }
            )

    for m in method_keys:
        assert total_edges[m] == 2916

    rel_df = pd.DataFrame(rel_rows)
    assert len(rel_df) == 300
    rel_df.to_csv(ev / "source38_releases.csv", index=False)

    # Aggregate target-side: equal-release within target parent, then equal across 39 target parents
    sum_rows: list[dict[str, object]] = []
    for m, label in METHODS:
        sub = rel_df.loc[rel_df["method"] == m]
        assert len(sub) == 75
        par = sub.groupby("parent", sort=True)[
            ["archive_C", "base_C", "ctrlA_C", "ctrlB_C", "ctrlA_sort_exact0_C", "base_rev_exact0_C"]
        ].mean()
        assert len(par) == 39

        b_vec = par["base_C"].to_numpy(dtype=np.float64)
        a_vec = par["ctrlA_C"].to_numpy(dtype=np.float64)
        s_vec = par["ctrlB_C"].to_numpy(dtype=np.float64)
        da_vec = a_vec - b_vec
        ds_vec = s_vec - b_vec

        b_m = float(b_vec.mean())
        a_m = float(a_vec.mean())
        s_m = float(s_vec.mean())
        da_m = float(da_vec.mean())
        ds_m = float(ds_vec.mean())

        b_lo, b_hi = boot_ci(b_vec)
        a_lo, a_hi = boot_ci(a_vec)
        s_lo, s_hi = boot_ci(s_vec)
        da_lo, da_hi = boot_ci(da_vec)
        ds_lo, ds_hi = boot_ci(ds_vec)

        # Historical main table 39-parent verification
        hist_39 = float(leg.loc[m, "mean_39"])
        hist_from_rel = float(par["archive_C"].mean())
        assert abs(hist_39 - hist_from_rel) < 1e-12, (m, hist_39, hist_from_rel)
        base_minus_hist = b_m - hist_39
        n_hist_disc = int((sub["base_minus_archive_C"].abs() > 1e-10).sum())

        # Non-PROMISE 25-parent diagnostic for Control A - Baseline
        nonp = sub.loc[sub["is_promise_target"] == 0].groupby("parent", sort=True)[["base_C", "ctrlA_C"]].mean()
        assert len(nonp) == 25
        da_nonp_vec = (nonp["ctrlA_C"] - nonp["base_C"]).to_numpy(dtype=np.float64)
        da_nonp_m = float(da_nonp_vec.mean())
        da_nonp_lo, da_nonp_hi = boot_ci(da_nonp_vec)

        # Sensitivity to strict == 0.0 under ASCII-sorted parent order and reversed Baseline order
        a_sort0_m = float(par["ctrlA_sort_exact0_C"].mean())
        b_rev0_m = float(par["base_rev_exact0_C"].mean())

        sum_rows.append(
            {
                "method": m,
                "label": label,
                "n_targets": 75,
                "n_parents": 39,
                "n_pairs": 15428,
                "n_edges": int(sub["n_src"].sum()),
                "n_fallbacks": int(sub["n_fallbacks"].sum()),
                "hist_archive_39": hist_39,
                "base_minus_hist_39": base_minus_hist,
                "n_hist_discrepant_releases": n_hist_disc,
                "base_39": b_m,
                "base_ci_lo": b_lo,
                "base_ci_hi": b_hi,
                "ctrlA_39": a_m,
                "ctrlA_ci_lo": a_lo,
                "ctrlA_ci_hi": a_hi,
                "ctrlA_minus_base_39": da_m,
                "ctrlA_minus_base_ci_lo": da_lo,
                "ctrlA_minus_base_ci_hi": da_hi,
                "ctrlB_39": s_m,
                "ctrlB_ci_lo": s_lo,
                "ctrlB_ci_hi": s_hi,
                "ctrlB_minus_base_39": ds_m,
                "ctrlB_minus_base_ci_lo": ds_lo,
                "ctrlB_minus_base_ci_hi": ds_hi,
                "ctrlA_minus_base_nonpromise25": da_nonp_m,
                "ctrlA_minus_base_nonpromise25_ci_lo": da_nonp_lo,
                "ctrlA_minus_base_nonpromise25_ci_hi": da_nonp_hi,
                "base_all_src_eq_pairs": int(sub["base_all_src_eq"].sum()),
                "base_exact0_ties": int(sub["base_exact0_ties"].sum()),
                "base_theory_zero_non_alleq": int(sub["base_theory_zero_non_alleq"].sum()),
                "base_near_ties_1e12": int(sub["base_near_ties_1e12"].sum()),
                "ctrlA_tol_ties": int(sub["ctrlA_tol_ties"].sum()),
                "ctrlA_sort_exact0_ties": int(sub["ctrlA_sort_exact0_ties"].sum()),
                "ctrlA_sort_near_ties_1e12": int(sub["ctrlA_sort_near_ties_1e12"].sum()),
                "ctrlA_sort_exact0_minus_tol_pp": 100.0 * (a_sort0_m - a_m),
                "base_rev_exact0_minus_base_pp": 100.0 * (b_rev0_m - b_m),
                "single_total_evals": int(sub["single_total_evals"].sum()),
                "single_exact0_ties": int(sub["single_exact0_ties"].sum()),
                "single_near_ties_1e12": int(sub["single_near_ties_1e12"].sum()),
                "min_true_nonzero_base": float(sub["min_true_nonzero_base"].min()),
                "min_true_nonzero_ctrlA": float(sub["min_true_nonzero_ctrlA"].min()),
                "min_true_nonzero_single": float(sub["min_true_nonzero_single"].min()),
            }
        )

    sum_df = pd.DataFrame(sum_rows)
    assert len(sum_df) == 4
    sum_df.to_csv(ev / "source38_summary.csv", index=False)
    build_tex_table(sum_df, ev.parent / "generated/source38.tex")

    print(f"Verified 4 methods x 75 targets (2,916 edges/method, 15,428 pairs; max half-int dev={max_halfint_dev:.2e}).")
    for r in sum_df.itertuples(index=False):
        print(
            f"  {r.label:9s} | Hist={r.hist_archive_39:.4f} (drift={100*r.base_minus_hist_39:+.4f} pp, {r.n_hist_discrepant_releases}/75) | "
            f"Base={r.base_39:.4f}[{r.base_ci_lo:.4f},{r.base_ci_hi:.4f}] | "
            f"CtrlA={r.ctrlA_39:.4f}[{r.ctrlA_ci_lo:.4f},{r.ctrlA_ci_hi:.4f}] ({100*r.ctrlA_minus_base_39:+.2f}[{100*r.ctrlA_minus_base_ci_lo:+.2f},{100*r.ctrlA_minus_base_ci_hi:+.2f}]) | "
            f"CtrlB={r.ctrlB_39:.4f}[{r.ctrlB_ci_lo:.4f},{r.ctrlB_ci_hi:.4f}] ({100*r.ctrlB_minus_base_39:+.2f}[{100*r.ctrlB_minus_base_ci_lo:+.2f},{100*r.ctrlB_minus_base_ci_hi:+.2f}]) | "
            f"sort0_shift={r.ctrlA_sort_exact0_minus_tol_pp:+.6f} pp"
        )


if __name__ == "__main__":
    main()
