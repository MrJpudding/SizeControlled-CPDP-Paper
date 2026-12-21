"""Optional external extraction. ROOT, LAB, OUT are positional arguments. Use Lizard 1.26.1."""
import json,sys,re,hashlib,subprocess as sp
from pathlib import Path
import pandas as pd,numpy as np
from history_extract39 import run_git
base,lab,out=map(Path,sys.argv[1:])
ev=Path(__file__).resolve().parent
a=base/'01_sealed_legacy_and_core/reconstruct_p2'
b=base/'03_p5_remediation/step2_holdout2'
h=pd.read_csv(ev/'history39_counts.csv').set_index('pair_id')
sel=pd.read_csv(ev/'history39_pairs.csv').query('locked_cb==locked_cc')
raw=[];hashes={}
for i,f in enumerate([lab/'reconstruct_p4_holdout_llm/holdout80_deepseek_raw_cache.jsonl',b/'eval/holdout2_deepseek_raw_cache.jsonl'],1):
 hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 for row in map(json.loads,f.read_text('utf-8-sig').splitlines()):
  ok=bool(row['parse_ok'] and not row['failed']) if i==1 else bool(row['ok'])
  raw.append([row['pair_id'],i,row['direction'],int(ok),row['score'] if ok else None])
d=pd.DataFrame(raw,columns='pair_id cohort direction valid score'.split())
assert not d.duplicated(['pair_id','direction']).any() and len(d)==480
d.to_csv(out/'flash64.csv',index=False)
(out/'rawhash64.json').write_text(json.dumps(hashes,indent=2))
print(d.groupby(['cohort','direction']).valid.agg(['sum','size']),flush=True)
rows=[]
for tag,file,cache in [('H1',a/'p2a_holdout_pairs.csv',lab/'_ccfa_p2_work/repos'),('H2',b/'holdout2_pairs.csv',b/'repos_cache')]:
 for r in pd.read_csv(file).itertuples():
  if r.pair_id not in set(sel.pair_id):continue
  repo=cache/r.repo
  assert run_git(repo,'rev-parse',r.commit_sha+'^1').strip()==r.parent_sha
  t=int(h.at[r.pair_id,'parent_ts'])
  assert int(run_git(repo,'show','-s','--format=%ct',r.parent_sha).strip())==t
  shallow=Path(run_git(repo,'rev-parse','--path-format=absolute','--git-path','shallow').strip())
  bounds=set(shallow.read_text().splitlines()) if shallow.exists() else set()
  visible=set(run_git(repo,'rev-list',r.parent_sha).splitlines())
  for side in ('buggy','clean'):
   path=getattr(r,side+'_path')
   log=run_git(repo,'log','--full-history','--no-merges','--no-renames','--no-ext-diff','--format=%ct%x09%s',r.parent_sha,'--',path)
   events=[(int(x.split('\t',1)[0]),x.partition('\t')[2]) for x in log.splitlines() if x.strip()]
   prior=[(t-u,msg) for u,msg in events if u<=t]
   yr=[(age,msg) for age,msg in prior if age<365*86400]
   assert len(yr)==h.at[r.pair_id,'commits_'+side],(r.pair_id,side,len(yr))
   fix=[age for age,msg in yr if re.search(r'\b(?:fix(?:ed|es|ing)?|bugs?|defects?|patch(?:ed|es)?)\b',msg,re.I)]
   weighted=sum(2**(-age/(90*86400)) for age in fix)
   src=run_git(repo,'show',r.parent_sha+':'+path)
   code="import sys,lizard; f=lizard.analyze_file.analyze_source_code(sys.argv[1],sys.stdin.read());print(sum(v.cyclomatic_complexity for v in f.function_list),len(f.function_list))"
   try:
    result=sp.run([sys.executable,'-B','-c',code,'file.'+path.split('.')[-1]],input=src,encoding='utf8',capture_output=True,timeout=25,check=True)
    cc,n=map(int,result.stdout.split())
   except (sp.SubprocessError,ValueError):cc=n=None
   rows.append([r.pair_id,tag,r.repo,side,len(bounds&visible),len(prior),len(yr),len(fix),weighted,cc,n])
  print(len(rows)//2,r.repo,flush=True)
  pd.DataFrame(rows,columns='pair_id cohort repo side shallow visible annual fix_count decay complexity functions'.split()).to_csv(out/'controls64.csv',index=False)
assert len(rows)==78

