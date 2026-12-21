"""Optional local replay. Arguments: archive root, H1 cache, H2 cache, output directory."""
from pathlib import Path
import sys,pandas as pd,numpy as np,subprocess as sp,json,hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from placebo47_extract import BatchBlobReader,is_prod_source,git_env
from budget53_budget import read_corpora
root,h1,h2,out=map(Path,sys.argv[1:])
panels,_=read_corpora(root)
ref=pd.read_csv('history39_counts.csv').set_index('pair_id')
def process(job):
 k,repo,f=job
 cache=(h1 if k=='holdout1' else h2)/repo
 def git(*args):return sp.check_output(['git','--no-optional-locks','--no-lazy-fetch','--literal-pathspecs','-C',str(cache),*args],env=git_env(),timeout=300)
 lang=f.language.iloc[0]
 assert f.language.nunique()==1
 reader=BatchBlobReader(cache,lang)
 logs=[]
 try:
  for pid,r in f.iterrows():
   v=ref.loc[pid]; ts=int(v.parent_ts)
   assert git('rev-parse',r.commit_sha+'^1').strip().decode()==r.parent_sha
   assert int(git('show','-s','--format=%ct',r.parent_sha))==ts
   blobs={}
   for rec in git('ls-tree','-rz',r.parent_sha).split(b'\0'):
    if not rec:continue
    info,path=rec.split(b'\t',1);mode,kind,oid=info.split()
    path=path.decode('utf8','surrogateescape')
    if mode in (b'100644',b'100755') and kind==b'blob' and is_prod_source(path,lang):
     blobs[path]=oid.decode()
   changed=set(git('diff','--no-renames','--name-only','-z',r.parent_sha,r.commit_sha,'--').decode('utf8','surrogateescape').split('\0'))
   assert r.buggy_path in changed and r.clean_path not in changed
   start=ts-365*86400
   hist=Counter()
   raw=git('log','--full-history','--no-merges','--no-renames','--no-ext-diff','--since-as-filter=@'+str(start),'--format=@@%ct','--name-only','-z',r.parent_sha,'--')
   ok=False
   for elem in raw.split(b'\0'):
    if elem.startswith(b'@@') and elem[2:].isdigit():ok=start<int(elem[2:])<=ts
    elif ok and elem:hist[elem.removeprefix(b'\n').decode('utf8','surrogateescape')]+=1
   assert hist[r.buggy_path]==v.commits_buggy and hist[r.clean_path]==v.commits_clean,(pid,hist[r.buggy_path],v.commits_buggy,hist[r.clean_path],v.commits_clean)
   pool=[]
   for path,oid in blobs.items():
    good,size,n=reader.inspect_blob(oid)
    if not good or n<30:continue
    if path in changed and path!=r.buggy_path:continue
    role=1 if path==r.buggy_path else 2 if path==r.clean_path else 0
    pool.append((role,n,hist[path]))
   rows=np.asarray(pool,dtype=int)
   b=rows[rows[:,0]==1];c=rows[rows[:,0]==2]
   logs.append([pid,repo,v.cohort,len(blobs),len(rows),len(b),len(c),int(b[0,1]) if len(b) else 0,int(c[0,1]) if len(c) else 0,r.sloc_buggy,r.sloc_clean])
   np.save(out/(pid+'.npy'),rows)
 finally:reader.close()
 print(k,repo,len(logs),flush=True)
 return logs
jobs=[(k,r,g) for k in ('holdout1','holdout2') for r,g in panels[k].groupby('repo')]
out.mkdir(exist_ok=True)
with ThreadPoolExecutor(4) as ex:rows=sum(ex.map(process,jobs),[])
assert len(rows)==240
pd.DataFrame(rows,columns='pair_id repo cohort n_prod n_pool pos ctrl sloc_pos sloc_ctrl orig_pos orig_ctrl'.split()).to_csv(out/'inventory.csv',index=False)

