"""Optional read-only extraction. Arguments: HDP root, lab root, destination."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,re,pandas as pd
from history_extract39 import run_git
base,lab,out=map(Path,sys.argv[1:])
a=base/'01_sealed_legacy_and_core/reconstruct_p2'
b=base/'03_p5_remediation/step2_holdout2'
h=pd.read_csv('history39_counts.csv').set_index('pair_id')
def fetch(job):
 r,cache,tag=job
 repo=cache/r.repo
 assert run_git(repo,'rev-parse',r.commit_sha+'^1').strip()==r.parent_sha
 t=int(h.at[r.pair_id,'parent_ts'])
 assert int(run_git(repo,'show','-s','--format=%ct',r.parent_sha).strip())==t
 row=[r.pair_id,tag,r.repo]
 for side in ('buggy','clean'):
  path=getattr(r,side+'_path')
  log=run_git(repo,'log','--full-history','--no-merges','--no-renames','--no-ext-diff','--format=%ct%x09%s',r.parent_sha,'--',path)
  events=[(t-int(x.split('\t',1)[0]),x.partition('\t')[2]) for x in log.splitlines() if x.strip()]
  yr=[(age,msg) for age,msg in events if 0<=age<365*86400]
  assert len(yr)==h.at[r.pair_id,'commits_'+side],r.pair_id
  row.extend([len(yr),sum(age<180*86400 for age,msg in yr),sum(age>=180*86400 for age,msg in yr),sum(not re.search(r'\b(?:fix(?:ed|es|ing)?|bugs?|defects?|patch(?:ed|es)?)\b',msg,re.I) for age,msg in yr)])
 return row
jobs=[]
for tag,file,cache in [('H1',a/'p2a_holdout_pairs.csv',lab/'_ccfa_p2_work/repos'),('H2',b/'holdout2_pairs.csv',b/'repos_cache')]:
 jobs.extend((r,cache,tag) for r in pd.read_csv(file).itertuples())
cols=['pair_id','cohort','repo']+[k+'_'+side for side in ['buggy','clean'] for k in ['annual','recent','older','unmarked']]
rows=[]
with ThreadPoolExecutor(4) as pool:
 for row in pool.map(fetch,jobs):
  rows.append(row)
  if len(rows)%20==0:print(len(rows),flush=True)
assert len(rows)==240
pd.DataFrame(rows,columns=cols).to_csv(out/'pathcounts67.csv',index=False)

