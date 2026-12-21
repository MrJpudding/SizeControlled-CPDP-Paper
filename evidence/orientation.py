from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
df=pd.read_csv('direction_scores.csv',float_precision='round_trip')
M=np.load('modules.npz')
R=[]
assert df.groupby(['target','idx']).method.nunique().eq(5).all()
assert not df.duplicated(['method','target','idx']).any()
for (m,t),g in df.groupby(['method','target']):
 y=g.y.values
 assert np.array_equal(M[t+'/y'].ravel()[g.idx],y)
 assert np.isfinite(g.score).all()
 n=int(sum(y));z=len(y)-n
 assert n*z
 a=(rankdata(g.score)[y==1].sum()-n*(n+1)/2)/(n*z)
 R.append([m,t,len(y),n,a,g.fallback.max(),g.score.nunique()])
r=pd.DataFrame(R,columns='method target n n_pos auc fallback distinct'.split())
r.to_csv('direction_release.csv',index=False)
print('Missing',set(pd.read_csv('eligibility.csv').target)-set(r.target))
print(r.groupby('method').agg(n=('target','size'),mean=('auc','mean'),above=('auc',lambda x:(x>.5).sum()),constant=('distinct',lambda x:(x==1).sum()),fallback=('fallback','sum')))

