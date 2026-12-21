"""From evidence/, run python -B export60.py EXTRA PREVIOUS after extra60.py and expanded_refit.py.
EXTRA contains the 151 new cells; PREVIOUS contains the 1,349 prior cells."""
from pathlib import Path
import sys,numpy as np,pandas as pd
extra,prev=map(Path,sys.argv[1:])
p=pd.read_csv('matching25_pairs.csv').query("scheme=='assigned_C'")
m=np.load('modules.npz')
r=np.load('source_ranks38.npz')
old=np.load('source_delta.npz')
sources=pd.read_csv('eligibility.csv').set_index('target').parent.to_dict()
out={};fb=[];runs=[]
for folder,n in [(extra,151),(prev,1349)]:
 plan=pd.read_csv(folder/'plan.csv')
 assert len(plan)==n
 for row in plan.itertuples():
  t,b=row.target,row.method
  with np.load(folder/'cells'/f'{row.k:02}_{b}.npz') as x:
   assert str(x['method'])==b and str(x['target'])==t
   src=list(x['keys']);idx=list(r[t+'/sources'])
   assert set(src)==set(idx)=={u for u in sources if u.split('/')[0]!=t.split('/')[0] and sources[u]!=sources[t]} and len(src)==len(set(src))
   mat=x['ranks'];N=len(m[t+'/y'].ravel())
   assert mat.shape==(len(idx),N) and np.isfinite(mat).all()
   assert np.array_equal(mat.mean(0),x['score'])
   z=p[p.target==t]
   dif=(mat[:,z.pos_row_idx]-mat[:,z.neg_row_idx])*2*N
   assert np.max(abs(dif-np.rint(dif)))<1e-6
   dif=np.rint(dif).astype('int32')[[src.index(k) for k in idx]]
   if folder==prev:
    assert np.array_equal(dif,old[t][list(old['methods']).index(b)])
   else:out[t+'/'+b]=dif
   runs.append([t,b,len(src),int(x['fb'].sum()),np.mean(.5+.5*np.sign(dif)),np.mean(.5+.5*np.sign(x['score'][z.pos_row_idx]-x['score'][z.neg_row_idx]))])
   for k,f in zip(src,x['fb']):
    if f:fb.append([k,t,b])
assert len(out)==151
np.savez_compressed('delta60.npz',**out)
pd.DataFrame(fb,columns=['source','target','method']).to_csv('flags60.csv',index=False)
pd.DataFrame(runs,columns='target method edges flags single float_ensemble'.split()).to_csv('replay60.csv',index=False)
print('exported',len(out),'checked',len(runs),'edge flags',len(fb))

