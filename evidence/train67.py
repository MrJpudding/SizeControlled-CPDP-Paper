"""Optional CPU training. Arguments: Phase2 cache directory, HDP directory, output directory."""
from ablation51_train import MODELS,read_corpora,load_model_embeddings,preprocess_features,fit_primary_head,SEEDS
from pathlib import Path
import sys,numpy as np,pandas as pd,torch,json,sklearn
from threadpoolctl import threadpool_limits
p2,hdp,out=map(Path,sys.argv[1:])
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
panels,texts,hashes=read_corpora(hdp)
tok=pd.read_csv('trunc52_pairs.csv').set_index(['model','pair_id'])

rows=[];meta={}
with threadpool_limits(limits=1):
 for model,_,limit,dim,rev in MODELS:
  emb,provenance=load_model_embeddings(model,dim,limit,rev,texts,p2)
  meta[model]=provenance
  L={};V={};T={}
  for k,p in panels.items():
   L[k]=np.log(np.r_[p.sloc_buggy,p.sloc_clean].astype(float))
   t=tok.loc[model].loc[p.index]
   with np.load(p2/'embeddings'/f'{model}_{k}.npz') as z:
    n=z['token_counts'].ravel()
   assert np.array_equal(n,np.r_[t.tokens_buggy,t.tokens_clean]) and n.min()>0
   T[k]=np.log(n.astype(float))
   V[k]=np.log(np.minimum(limit,n).astype(float))
  for rule,length,r in [('base',L,False),('sloc',L,True),('tokens',T,True),('cap',V,True)]:
   feat=preprocess_features(emb,length,r)
   for head in ['linear','mlp']:
    preds=fit_primary_head(feat,length['dev21'],head,r)
    for k,p in panels.items():
     if k=='dev21':continue
     b,c=preds[k]
     rows.append(pd.DataFrame(dict(model=model,head=head,rule=rule,pair_id=p.index,repo=p.repo.values,cohort=k,sb=b,sc=c)))
  print(model,'complete',flush=True)
d=pd.concat(rows,ignore_index=True)
assert len(d)==9600
d.to_csv(out/'scores67.csv',index=False)
(out/'training67.json').write_text(json.dumps(dict(torch=torch.__version__,sklearn=sklearn.__version__,seeds=SEEDS,caches=meta),indent=2))

