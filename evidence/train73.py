"""Run from evidence with raw benchmark folder, sealed core, v25 refits, and private work folder.
Requires train72.py. Global exact equality of cleaned metrics with identical sorted field names.
Omit all occurrences of repeated signatures, without looking at labels. Rematch and refit."""
import sys,hashlib,os
from pathlib import Path
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
import train72 as base
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
def prepare(args):
 base.init(args)
 m=base.m
 hashes={};seq={};allids=Counter();counts=[]
 for t,r in base.ds.items():
  cols=r['feat_cols'];order=np.argsort(cols)
  assert len(set(cols))==len(cols)
  f=np.asarray(r['X_raw'][:,order],dtype='<f8').copy()
  assert np.isfinite(f).all()
  f[f==0]=0
  prefix=('\0'.join(sorted(cols))+'\0').encode()
  hs=[hashlib.sha256(prefix+v.tobytes()).digest() for v in f]
  hashes[t]=hs;allids.update(hs)
 ids={h:i for i,h in enumerate(sorted(allids))}
 for t,r in base.ds.items():
  g=np.array([ids[v] for v in hashes[t]],dtype='int32')
  keep=np.array([allids[v]==1 for v in hashes[t]])
  y=r['y'][keep];l=r['loc'][keep]
  pi,ni=m.build_balanced_pairs(l,y)
  for key,val in zip(['group','pos','neg'],[g,pi,ni]):seq[t+'/'+key]=val
  counts.append([t,len(g),len(y),int(y.sum()),len(pi)])
 np.savez_compressed(base.out/'groups73.npz',**seq)
 pd.DataFrame(counts,columns='target total kept positive pairs'.split()).to_csv(base.out/'audit73.csv',index=False)
def train(t):
 out=base.out/base.files.loc[t].cache_filename
 if out.exists():return t,'cached'
 if t not in targets:return t,'no target pairs'
 src=sorted(k for k in sources if base.parents[k]!=base.parents[t])
 n=base.ds[t]['n_files']
 a=[]
 for model in base.models:
  mat=[]
  for k in src:
   pred,fb=base.m.MODEL_FUNCS[model](base.ds[k],base.ds[t])
   assert not fb and np.isfinite(pred).all()
   r=base.m.percentile_rank_normalize(pred)*2*n
   assert np.abs(r-r.round()).max()<1e-7 and 2*n<65536
   mat.append(r.round().astype('uint16'))
  a.append(np.stack(mat))
 np.savez_compressed(out,sources=src,ranks=np.stack(a))
 return t,len(src)
def init(args):
 global targets,sources
 base.init(args)
 m=base.m
 a0=pd.read_csv(base.out/'audit73.csv')
 targets=set(a0.loc[a0.pairs>0,'target'])
 sources=set(a0.loc[(a0.positive>=2)&(a0.kept-a0.positive>=2),'target'])
 with np.load(base.out/'groups73.npz') as a:
  counts=np.bincount(np.concatenate([a[t+'/group'] for t in base.ds]))
  for t,r in base.ds.items():
   if t not in targets|sources:continue
   keep=counts[a[t+'/group']]==1
   y=r['y'][keep];l=r['loc'][keep]
   X=m.percentile_rank_normalize(r['X_raw'][keep]);sig=m.source_signed_corr(X,y)
   r.update(y=y,loc=l,X_rank=X,signed_corr=sig,abs_corr=np.abs(sig),centrality=m.feature_centrality(X),n_files=len(y))
if __name__=='__main__':
 args=sys.argv[1:]
 if not (Path(args[-1])/'groups73.npz').exists():prepare(args)
 with ProcessPoolExecutor(4,initializer=init,initargs=(args,)) as pool:
  for z in pool.map(train,pd.read_csv('inputs68.csv').target):print(z,flush=True)
