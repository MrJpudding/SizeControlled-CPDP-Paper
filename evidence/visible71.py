"""Run from evidence. Inputs: sealed project, benchmark cache root, output folder.
Read-only Git, no fetch. Times exclude parent verification and reading the primary score."""
from pathlib import Path
import sys,time,hashlib,pandas as pd
from history_extract39 import run_git
base,lab,out=map(Path,sys.argv[1:])
a=base/'01_sealed_legacy_and_core/reconstruct_p2'
b=base/'03_p5_remediation/step2_holdout2'
h=pd.read_csv('history39_counts.csv').set_index('pair_id')
rows=[]
for tag,file,cache in [('H1',a/'p2a_holdout_pairs.csv',lab/'_ccfa_p2_work/repos'),('H2',b/'holdout2_pairs.csv',b/'repos_cache')]:
 for r in pd.read_csv(file).itertuples():
  ref=h.loc[r.pair_id]
  repo=cache/r.repo
  assert run_git(repo,'rev-parse',r.commit_sha+'^1').strip()==r.parent_sha
  t=int(run_git(repo,'show','-s','--format=%ct',r.parent_sha).strip())
  assert t==ref.parent_ts
  x=dict(pair_id=r.pair_id,repo=r.repo,cohort=tag,parent_ts=t,event_ts=int(run_git(repo,'show','-s','--format=%ct',r.commit_sha).strip()),shallow=run_git(repo,'rev-parse','--is-shallow-repository').strip()=='true',tied=ref.builder_buggy==ref.builder_clean)
  start=time.perf_counter()
  for side in ['buggy','clean']:
   path=getattr(r,side+'_path')
   log=run_git(repo,'log','--full-history','--no-merges','--no-renames','--no-ext-diff','--format=%ct',r.parent_sha,'--',path)
   ages=[t-int(z) for z in log.splitlines() if z.strip()]
   assert sum(0<=z<365*86400 for z in ages)==ref['commits_'+side]
   x['visible_'+side]=sum(z>=0 for z in ages)
   x['future_clock_'+side]=sum(z<0 for z in ages)
  x['elapsed_ms']=(time.perf_counter()-start)*1000
  for side in ['buggy','clean']:
   path=getattr(r,side+'_path')
   x['blob_'+side]=run_git(repo,'rev-parse',r.parent_sha+':'+path).strip()
  rows.append(x)
  if len(rows)%40==0:print(len(rows),flush=True)
d=pd.DataFrame(rows)
assert len(d)==d.pair_id.nunique()==240
print(d.groupby('cohort')[['shallow','tied']].sum(),d.elapsed_ms.median())
d.to_csv(out/'visible71.csv',index=False)
