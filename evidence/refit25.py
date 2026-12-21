"""Rebuild six further scores on all 75 targets, excluding same-parent edges.
Run python -B refit25.py --raw <75 CSV and original code root> --sealed <sealed archive>.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

CORE = "ccfa_step1_outputs"
EXT = "ccfa_step1_supp_post2020_outputs"
FIVE = "ccfa_step5_redteam_hardening_outputs"
PHASE = "phase1_post2020_hdp"
LC = ("AEEEM", "LC")
LUCENE = [("PROMISE", "lucene-" + v) for v in ("2.0", "2.2", "2.4")]
TARGETS = {LC, *LUCENE}
METRICS = ["auc_full", "auc_tertile", "auc_decile", "auc_paired"]
KEY = ["model", "family", "project"]
SEED = 42
N_BOOT = 50000


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dataset_key(d):
    return d["family"], d["project"]


def interval(values):
    v = np.asarray(values, dtype=float)
    ix = np.random.default_rng(SEED).integers(len(v), size=(N_BOOT, len(v)))
    return list(np.percentile(v[ix].mean(axis=1), [2.5, 97.5]))


def rebuild(job, *, raw, paths, data, parents):
    target, methods = job
    s1 = load_module("step1_readonly", paths["core_script"])
    s5 = load_module("step5_readonly", paths["five_script"])
    s5.s1 = s1
    cpu = load_module("hdp_post2020_cpu_algos", raw / PHASE / "hdp_post2020_cpu_algos.py")
    deep = load_module("hdp_post2020_deep_algos", raw / PHASE / "hdp_post2020_deep_algos.py") if any(m in DEEP for m in methods) else None
    tgt = next(d for d in data if dataset_key(d) == target)
    candidates = [d for d in data if d["family"] != tgt["family"] and parents[dataset_key(d)] != parents[target]]
    direct = {
        "ManualDown_Size": lambda: tgt["loc"],
        "SingleMetric_Complexity": lambda: tgt["cc_vals"],
        "CLAMI": lambda: s1.clami_scores(tgt["X_rank"])[0],
        "TargetOnly_MeanRank": lambda: s5.targetonly_meanrank_scores(tgt),
    }
    ranks={}
    per_target = []
    scores_out = []
    for model in methods:
        if model in direct:
            before = after = direct[model]()
            old_n = new_n = old_fallback = new_fallback = 0
        else:
            old_sum = np.zeros(tgt["n_files"], dtype=float)
            new_sum = old_sum.copy()
            old_n = new_n = old_fallback = new_fallback = 0
            for src in candidates:
                keep = parents[dataset_key(src)] != parents[target]
                try:
                    if model in s1.MODEL_FUNCS:
                        pred, fallback = s1.MODEL_FUNCS[model](src, tgt)
                    elif model == "HDP_CTKCCA_Fixed":
                        pred, fallback, _ = s5.fit_predict_ctkcca_fixed(src["X_raw"], src["y"], tgt["X_raw"], reg=s5.KCCA_REG, seed=SEED)
                    elif model == "HDP_Random_SignFlip_LR":
                        pred, fallback = s5.hdp_random_signflip_lr(src, tgt), False
                    else:
                        kwargs = {"seed": SEED}
                        fn = cpu.CPU_ALGO_REGISTRY.get(model)
                        if fn is None:
                            fn = deep.DEEP_ALGO_REGISTRY[model]
                            kwargs["device"] = "cpu"
                        pred, fallback = fn(src["X_raw"], src["y"], tgt["X_raw"], **kwargs)
                    pred = np.asarray(pred, dtype=float)
                    if pred.shape != old_sum.shape or not np.isfinite(pred).any():
                        raise ValueError("invalid source predictions")
                    pred = np.nan_to_num(pred, nan=0.0 if model in s1.MODEL_FUNCS else 0.5, posinf=1.0, neginf=0.0)
                except Exception as exc:
                    raise RuntimeError(f"{model} {dataset_key(src)} -> {target}") from exc
                ranked = s1.percentile_rank_normalize(pred)
                ranks[model+"/"+"/".join(dataset_key(src))]=ranked
                old_sum += ranked
                old_n += 1
                old_fallback += int(fallback)
                if keep:
                    new_sum += ranked
                    new_n += 1
                    new_fallback += int(fallback)
            before, after = old_sum / old_n, new_sum / new_n
        old, new = [s1.eval_all_metrics(sc, tgt["y"], tgt["loc"], tgt["p_idx"], tgt["n_idx"]) for sc in (before, after)]
        per_target.append(dict(model=model, family=target[0], project=target[1],
                               before={m: float(old[m]) if np.isfinite(old[m]) else .5 for m in METRICS},
                               after={m: float(new[m]) if np.isfinite(new[m]) else .5 for m in METRICS},
                               old_n=old_n, new_n=new_n, old_fallback=old_fallback, new_fallback=new_fallback))
        scores_out.append((model, before, after))
        print(target, model, old["auc_paired"], new["auc_paired"], flush=True)
    return per_target, scores_out,ranks


DEEP = {"HDP_FD_HDP_2026", "HDP_FedCPDP_2026", "HDP_MNAFM_2025", "HDP_PEAPOD_2025", "HDP_ENTL_2023"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    raw, sealed, out = [p.resolve() for p in (args.raw, args.sealed, args.out)]
    assert not any(out.is_relative_to(p) for p in (raw, sealed))
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "core_script": sealed / CORE / "run_ccfa_step1_all2all.py",
        "five_script": sealed / FIVE / "run_step5b_step1_ctkcca_and_stats_audit.py",
        "core_metrics": sealed / CORE / "step1_project_cluster_metrics.csv",
        "edge_archive": sealed / CORE / "step1_all2all_directed_pairs.csv",
        "core_16": sealed / "reconstruct_p0/p0a_project_method_metrics.csv",
        "parents": sealed / "reconstruct_p0/p0a_parent_repo_mapping.csv",
        "ext_metrics": raw / EXT / "step1_supp_post2020_project_metrics.csv",
        "frozen_pairs": sealed / "results_v15/stage1_matched_pairs_detail.csv",
    }
    s1 = load_module("step1_readonly", paths["core_script"])
    s1.BASE_DIR = raw
    raw_files = [p for family in s1.FAMILIES for p in sorted((raw / family).glob("*.csv"))]
    inputs = list(paths.values()) + raw_files + [raw / PHASE / f"hdp_post2020_{part}_algos.py" for part in ("cpu", "deep")]
    assert len(raw_files) == 75
    input_hashes = {str(p): digest(p) for p in inputs}
    data, regenerated, _, _, _ = s1.load_all_datasets()
    frozen = pd.read_csv(paths["frozen_pairs"])
    pair_columns = ["family", "project", "pair_id", "pos_row_idx", "neg_row_idx", "loc_pos", "loc_neg"]
    pd.testing.assert_frame_equal(frozen[pair_columns], regenerated[pair_columns], check_exact=True)
    assert len(frozen) == 15428
    pairs = dict(tuple(frozen.groupby(["family", "project"])))
    for d in data:
        p = pairs[dataset_key(d)]
        d["p_idx"] = p.pos_row_idx.to_numpy()
        d["n_idx"] = p.neg_row_idx.to_numpy()

    old_parents = {tuple(k.split("/", 1)): r.parent for r in pd.read_csv(paths["parents"]).itertuples() for k in r.members.split(";")}
    parents = {k: "apache_lucene" if k in TARGETS else p for k, p in old_parents.items()}
    assert len(old_parents) == 75 and len(set(old_parents.values())) == 40 and len(set(parents.values())) == 39
    ordered = [dataset_key(d) for d in data]
    old_edges = {(s, t) for s in ordered for t in ordered if s[0] != t[0]}
    edge_archive = pd.read_csv(paths["edge_archive"])
    assert len(edge_archive) == 2922 and old_edges == {
        ((r.source_family, r.source_project), (r.target_family, r.target_project)) for r in edge_archive.itertuples()
    }
    edges = {(s, t) for s, t in old_edges if parents[s] != parents[t]}
    removed = old_edges - edges
    assert len(edges) == 2916 and removed == {(LC, l) for l in LUCENE} | {(l, LC) for l in LUCENE}

    read = partial(pd.read_csv, float_precision="round_trip")
    core = read(paths["core_16"])
    ext = read(paths["ext_metrics"])
    original = pd.concat([core[KEY + ["auc_full", "auc_paired"]], ext[KEY + METRICS]], ignore_index=True).set_index(KEY).sort_index()
    assert original.index.is_unique and len(original) == 28 * 75

    methods=['SingleMetric_Complexity','CLAMI','HDP_PCA','HDP_CORAL','HDP_KS_Nam','HDP_Random_SignFlip_LR']
    worker=partial(rebuild,raw=raw,paths=paths,data=data,parents=parents)
    scores={};details=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for d,(res,vals,ranks) in zip(data,pool.map(worker,[(t,methods) for t in ordered],chunksize=3)):
            key='/'.join(dataset_key(d))
            details.extend(res)
            np.savez_compressed(out/(key.replace('/','__')+'.npz'),**ranks)
            scores[key+'/ManualDown_Size']=d['loc']
            scores[key+'/y']=d['y']
            for m,_,sc in vals:scores[key+'/'+m]=sc
    assert all(digest(Path(k))==v for k,v in input_hashes.items())
    (out/'audit.json').write_text(json.dumps(dict(inputs=input_hashes,results=details),default=float))
    np.savez_compressed(out/'additional25.npz',**scores)
if __name__=='__main__':main()
