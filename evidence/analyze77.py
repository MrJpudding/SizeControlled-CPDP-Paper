"""Reconstruct the order-balanced local judge diagnostic from raw logit gaps."""
import pandas as pd,numpy as np,json
from pathlib import Path
def judge(v):
 return (v>1e-12).astype(float)+.5*(abs(v)<=1e-12)
def summarize(data):
 result=[]
 for tag in ['H1','H2','Pooled']:
  w=data[data.cohort==tag] if tag!='Pooled' else data
  z=w.assign(change=w.relaxed-w.strong).groupby('repo').change.agg(['sum','size']).to_numpy()
  a=np.random.default_rng(42).integers(len(z),size=(50000,len(z)))
  b=z[a].sum(axis=1)
  lo,hi=np.percentile(b[:,0]/b[:,1],[2.5,97.5])
  r=dict(cohort=tag,n=len(w),repos=len(z),files_cut=int((w.n1>768).sum()+(w.n2>768).sum()),pairs_cut=((w.n1>768)|(w.n2>768)).sum(),strong=w.strong.mean(),relaxed=w.relaxed.mean(),changed=(w.strong!=w.relaxed).sum(),gain=(w.strong<w.relaxed).sum(),loss=(w.strong>w.relaxed).sum(),delta=(w.relaxed-w.strong).mean(),lo=lo,hi=hi)
  for key in ['strong','relaxed']:
   x=w[key+'_ab'];y=w[key+'_ba']
   r[key+'_first']=(judge(x)+judge(y)).mean()/2
   r[key+'_inconsistent']=(judge(x)!=judge(-y)).sum()
   r[key+'_ties']=(w[key]==.5).sum()
   r[key+'_rawties']=(judge(x)==.5).sum()+(judge(y)==.5).sum()
  result.append(r)
 return pd.DataFrame(result)
rows=[json.loads(z) for z in Path('forward77.jsonl').read_text('utf8').splitlines()]
idx=pd.read_csv('length76.csv')
idx=idx[idx.cohort!='Dev'][['pair_id','repo','cohort']].reset_index(drop=True)
assert idx.pair_id.tolist()==[r['pair_id'] for r in rows] and len(rows)==240 and idx.pair_id.is_unique
assert idx.cohort.tolist()==[r['cohort'] for r in rows]
idx[['n1','n2']]=np.array([r['sizes'] for r in rows])
m=np.array([r['margins'] for r in rows])
assert np.isfinite(m).all() and (idx[['n1','n2']]>0).all().all()
for j,k in enumerate(['strong','relaxed']):
 x,y=m[:,2*j:2*j+2].T
 idx[k+'_ab']=x;idx[k+'_ba']=y
 idx[k]=judge((x-y)/2)
out=summarize(idx)
print(out.to_string(index=False))
idx.to_csv('decoder77.csv',index=False)
out.to_csv('premise77.csv',index=False)

