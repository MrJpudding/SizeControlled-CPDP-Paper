"""Optional CPU extension. Run from evidence. Arguments: raw root, sealed core root, refit cache, output folder.
All source percentile ranks encoded as integer doubled midranks. Historical refits are read-only."""
import sys,os,hashlib,importlib.util
from pathlib import Path
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
models=['HDP_PCA','HDP_CORAL']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def init(args):
 global raw,sealed,cache,out,m,parents,source,ds,files
 raw,sealed,cache,out=map(Path,args)
 info=pd.read_csv('inputs68.csv').set_index('target')
 parents=info.parent.to_dict()
 files=pd.read_csv('source_ranks38_check.csv').set_index('target')
 p=sealed/'ccfa_step1_outputs/run_ccfa_step1_all2all.py'
 assert sha(p)==pd.read_csv('bindings68.csv').set_index('method').at['HDP_PCA','sha256']
 spec=importlib.util.spec_from_file_location('core72',p)
 m=importlib.util.module_from_spec(spec);sys.modules['core72']=m;spec.loader.exec_module(m)
 m.BASE_DIR=raw;m.OUT_DIR=out
 m.log=lambda *a:None
 for t,r in info.iterrows():assert sha(raw/t.split('/')[0]/r.filename)==r.sha256
 data=m.load_all_datasets()[0]
 ds={r['family']+'/'+r['project']:r for r in data}
 assert set(ds)==set(parents) and len(set(info.sha256))==75
 with np.load('modules.npz') as z:
  for t,r in ds.items():
   assert np.array_equal(r['y'],z[t+'/y'].ravel()) and np.array_equal(r['loc'],z[t+'/ManualDown_Size'].ravel())
def run(t):
 f=files.loc[t]
 dest=out/f.cache_filename
 if dest.exists():return t,'cached'
 src=sorted(k for k in ds if parents[k]!=parents[t])
 same=[k.split('/')[0]==t.split('/')[0] for k in src]
 assert sum(same)>0 and len(src)-sum(same)==f.valid_edges_per_method
 p=cache/f.cache_filename
 assert sha(p)==f.cache_sha256
 n=ds[t]['n_files']
 def encode(v):
  r=v*(2*n)
  assert len(v)==n and np.isfinite(r).all() and np.abs(r-r.round()).max()<1e-7
  return r.round().astype('int32')
 a=[];diffs=[]
 with np.load(p) as old:
  for model in models:
   mat=[];done=False
   for k,new in zip(src,same):
    if not new:stored=encode(old[model+'/'+k])
    if new or not done:
     pred,fb=m.MODEL_FUNCS[model](ds[k],ds[t])
     assert not fb and np.isfinite(pred).all()
     val=encode(m.percentile_rank_normalize(pred))
     if not new:
      diffs.append(np.sum(val!=stored));done=True
    mat.append(val if new else stored)
   a.append(np.stack(mat))
 np.savez_compressed(dest,sources=src,same=same,ranks=np.stack(a),methods=models,cross_replay_changes=diffs)
 return t,len(src),sum(same),diffs
if __name__=='__main__':
 targets=pd.read_csv('inputs68.csv').target.tolist()
 assert len(sys.argv)==5
 with ProcessPoolExecutor(4,initializer=init,initargs=(sys.argv[1:],)) as pool:
  for z in pool.map(run,targets):print(z,flush=True)
