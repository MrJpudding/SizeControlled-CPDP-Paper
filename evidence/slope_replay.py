"""From evidence/ run with original external archive root and embedding directory's parent."""
from ablation51_train import *
from pathlib import Path
import sys
torch.set_num_threads(1)
panels,texts,hashes=read_corpora(Path(sys.argv[1]))
length={k:np.log(np.r_[p.sloc_buggy,p.sloc_clean].astype(float)) for k,p in panels.items()}
dev=length['dev21'];dy=dev-dev.mean()
old=pd.read_csv('ablation51_pairs.csv',float_precision='round_trip').query("head=='linear'")
rows=[]
with threadpool_limits(limits=1):
 for m,_,cap,dim,rev in MODELS:
  X,prov=load_model_embeddings(m,dim,cap,rev,texts,Path(sys.argv[2]))
  mu=X['dev21'].mean(axis=0);slope=dy@(X['dev21']-mu)/(dy@dy+1.)
  def resid(k,a):return (X[k]-mu-a*(length[k]-dev.mean())[:,None]*slope).astype(np.float32)
  z=StandardScaler().fit(resid('dev21',1))
  pca=PCA(n_components=32,random_state=42).fit(z.transform(resid('dev21',1)))
  F={'dev21':pca.transform(z.transform(resid('dev21',1)))}
  for k in ('holdout1','holdout2'):
   for i in (0,1,2): F[k+str(i)]=pca.transform(z.transform(resid(k,i/2)))
  for cond in ('r_only','rp'):
   scores=fit_primary_head(F,dev,head='linear',penalty=cond=='rp')
   for k in ('holdout1','holdout2'):
    ids=panels[k].index
    ref=old[old.model==m].set_index('pair_id').loc[ids]
    for h,side in enumerate(('sb','sc')):
     a=np.array([scores[k+str(i)][h] for i in range(3)])
     diff=abs(a[2]-ref[cond+'_'+side].values)
     print(m,k,cond,diff.max(),np.std(a[2]-ref[cond+"_"+side].values),flush=True)
     for j,pid in enumerate(ids):rows.append([m,cond,k,pid,side,length[k][j+h*len(ids)],*a[:,j],diff[j]])
d=pd.DataFrame(rows,columns='model cond cohort pair_id side log_size zero half full abs_error'.split())
assert len(d)==4800
d.to_csv('slope_scores.csv',index=False)
print('max replay discrepancy',d.abs_error.max())


