"""From evidence: python -B chunk_train.py HDP_ROOT EXTERNAL_WORK"""
from pathlib import Path
from budget53_train import *
import sys
w=Path(sys.argv[2])
torch.set_num_threads(1)
panels,texts=read_corpora(Path(sys.argv[1]))
length={k:np.log(np.concatenate([f.sloc_buggy,f.sloc_clean]).astype(np.float64)) for k,f in panels.items()}
rows=[];counts=[]
with threadpool_limits(limits=1):
 for m,_,dim,rev in MODELS:
  meta=json.loads((w/(m+'_full.json')).read_text())
  assert meta['finite'] and meta['n']==880
  assert meta['peak']<=6200000000
  emb={}
  for k,p in panels.items():
   data=[]
   for side in ('buggy','clean'):
    for j,pid in enumerate(p.index):
     with np.load(w/m/f'{k}_{side}_{j}.npz') as a:
      assert str(a['pid'])==pid
      info=json.loads(str(a['info']))
      n,nw,nt,dg,sha=info
      assert hashlib.sha256(texts[k][pid+'::'+side].encode()).hexdigest()==sha
      assert [k,side,j,pid,*info] in meta['records']
      assert nw==(n+meta['payload']-1)//meta['payload'] and nt==n+nw*(1024-meta['payload'])
      counts.append([m,k,pid,side,n,nw,nt])
      data.append(a['a'])
   emb[k]=np.asarray(data,dtype=np.float64)
   assert emb[k].shape==(2*len(p),2,dim) and np.isfinite(emb[k]).all()
  for i,view in enumerate(('first','all')):
   for cond,r,pen in CONDITIONS:
    z=preprocess_features({k:a[:,i,:].copy() for k,a in emb.items()},length,r)
    for head in ('linear','mlp'):
     pred=fit_primary_head(z,length['dev21'],head,pen)
     for k,f in panels.items():
      if k=='dev21':continue
      b,c=pred[k]
      for pid,repo,x,y in zip(f.index,f.repo,b,c,strict=True):rows.append([m,k,pid,repo,view,cond,head,x,y])
df=pd.DataFrame(rows,columns='model cohort pair_id repo view condition head sb sc'.split())
assert len(df)==3840 and np.isfinite(df[['sb','sc']]).all().all()
df.to_csv('window_pairs.csv',index=False)
pd.DataFrame(counts,columns='model cohort pair_id side tokens windows with_specials'.split()).to_csv('window_counts.csv',index=False)
