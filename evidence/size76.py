"""Paired replay of the three length-only controls. No selection on external data."""
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
data=Path('src/v17_3_en/data')
frames=[]
for tag,file,n,k in [('Dev','modern21_linear_logsloc_tol1e4_pairs',200,21),('H1','primary_5seed_gelu_holdout8_pairs',80,8),('H2','primary_5seed_gelu_holdout2_pairs',160,16)]:
 f=pd.read_csv(data/(file+'.csv'))[['pair_id','repo','sloc_buggy','sloc_clean']]
 assert len(f)==n and f.repo.nunique()==k and f.pair_id.is_unique
 frames.append(f.assign(cohort=tag))
df=pd.concat(frames,ignore_index=True)
assert df.repo.nunique()==45 and df.pair_id.is_unique
s=np.r_[df.sloc_buggy,df.sloc_clean]
assert s.min()>0
y=np.repeat([1,0],len(df))
dev=(df.cohort=='Dev').values
masks=[(dev&(df.repo!=r).values,(df.repo==r).values) for r in sorted(df.repo[dev].unique())]+[(dev,~dev)]
with threadpool_limits(limits=1):
 for name,model in [('linear',make_pipeline(StandardScaler(),LogisticRegression(random_state=42))),('spline',make_pipeline(SplineTransformer(n_knots=5,degree=3),StandardScaler(),LogisticRegression(random_state=42,max_iter=1000))),('boost',HistGradientBoostingClassifier(max_depth=3,max_iter=100,random_state=42))]:
  for scale,fn in [('log',np.log),('plus',np.log1p)]:
   x=fn(s.astype(float)).reshape(-1,1)
   scores=np.full(len(y),np.nan)
   for train,test in masks:
    assert not set(df.repo[train])&set(df.repo[test])
    a,b=np.tile(train,2),np.tile(test,2)
    assert np.isnan(scores[b]).all()
    scores[b]=model.fit(x[a],y[a]).predict_proba(x[b])[:,1]
   assert np.isfinite(scores).all()
   h,c=np.split(scores,2)
   df[name+'_'+scale]=np.select([h-c>1e-12,c-h>1e-12],[1.,0.],.5)
df.to_csv('length76.csv',index=False)
out=[]
for tag in ['Dev','H1','H2','Pooled']:
 g=df[df.cohort!= 'Dev'] if tag=='Pooled' else df[df.cohort==tag]
 for name in ['linear','spline','boost']:
  a=g[name+'_log'];b=g[name+'_plus']
  v=g.assign(delta=b-a).groupby('repo').delta.agg(['sum','size']).values
  rows=np.random.default_rng(42).integers(0,len(v),(50000,len(v)))
  sums=v[rows].sum(axis=1)
  lo,hi=np.percentile(sums[:,0]/sums[:,1],[2.5,97.5])
  out.append([tag,name,len(g),a.mean(),b.mean(),(a!=b).sum(),(b-a).mean(),lo,hi])
o=pd.DataFrame(out,columns=['cohort','model','n','log','plus','changed','delta','lo','hi'])
print(o.to_string(index=False))
o.to_csv('scale76.csv',index=False)

