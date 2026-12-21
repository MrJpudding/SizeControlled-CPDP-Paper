from pathlib import Path
import pandas as pd,numpy as np
p=pd.read_csv(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
q=pd.read_csv('matching25_pairs.csv').query("scheme=='assigned_C'")
M,N,Q=[np.load(a+'.npz') for a in ['modules','additional25','expanded_scores']]
o=np.load('source_ranks38.npz');e=np.load('source_delta.npz')
out=[]
for t in sorted(set(e.files)-{'methods'}):
 a=o[t+'/ranks'];n=len(M[t+'/y'].ravel())
 g=p[p.family+'/'+p.project==t];h=q[q.target==t]
 for ms,D,z in [(o['__methods__'],np.rint((a[:,:,0,:]-a[:,:,1,:])*2*n),g),(e['methods'],e[t],h)]:
  for m,v in zip(ms,D):
   key=t+'/'+m;s=next(x[key].ravel() for x in (M,N,Q) if key in x.files)
   f=s[z.pos_row_idx]-s[z.neg_row_idx];b=v.sum(0)
   i=np.sign(b)!=np.sign(f)
   assert np.all(b[i]==0) and np.all(abs(f[i])<1e-12),(t,m,sum(i))
   out.append([t,m,i.sum(),abs(f[i]).max(initial=0),np.sign(f[i]).sum()])
d=pd.DataFrame(out,columns='target method changes drift net'.split())
d.to_csv('ties_check.csv',index=False)
print(d.changes.sum(),d.drift.max(),(d.net!=0).sum(),(d.changes!=0).sum())
