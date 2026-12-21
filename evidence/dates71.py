"""Optional read-only extraction from original project, lab cache, and visible71 output folder."""
from history_extract39 import run_git
import pandas as pd,sys
from pathlib import Path
base,lab,out=map(Path,sys.argv[1:])
a=base/'01_sealed_legacy_and_core/reconstruct_p2'
b=base/'03_p5_remediation/step2_holdout2'
v=pd.read_csv(out/'visible71.csv').set_index('pair_id')
rows=[]
for tag,file,cache in [('H1',a/'p2a_holdout_pairs.csv',lab/'_ccfa_p2_work/repos'),('H2',b/'holdout2_pairs.csv',b/'repos_cache')]:
 for r in pd.read_csv(file).itertuples():
  author,event=run_git(cache/r.repo,'show','-s','--format=%at %ct',r.commit_sha).strip().split()
  assert int(event)==v.loc[r.pair_id,'event_ts']
  rows.append([r.pair_id,r.commit_date,int(author)])
d=pd.DataFrame(rows,columns=['pair_id','recorded_date','author_ts']).set_index('pair_id')
assert set(d.index)==set(v.index) and len(d)==len(v)==240
x=d.join(v[['cohort','repo','parent_ts','event_ts','shallow','visible_buggy','visible_clean','future_clock_buggy','future_clock_clean','elapsed_ms']])
x.to_csv(out/'times71.csv',float_format='%.6f')
for k in ['author_ts','parent_ts','event_ts']:print(k,(pd.to_datetime(x[k],unit='s',utc=True).dt.strftime('%Y-%m-%d')!=d.recorded_date).sum())
