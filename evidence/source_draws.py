import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import pandas as pd,numpy as np
d=pd.read_csv('expanded_cells.csv').set_index(['target','method'])
labels=pd.read_csv('eligibility.csv').set_index('target').parent.to_dict()
parents=sorted(set(labels.values()))
old=np.load('source_ranks38.npz');add=np.load('source_delta.npz')
m=list(old['__methods__'])+list(add['methods'])
assert len(set(m))==23
M=np.load('modules.npz')
ids=np.random.default_rng(42).integers(39,size=(5000,39))
w=np.stack([np.bincount(x,minlength=39) for x in ids])
w=np.vstack([np.ones(39),w])
acc={};rows=[]
for t in sorted(set(add.files)-{'methods'}):
 n=len(M[t+'/y'].ravel());a=old[t+'/ranks']
 y=np.rint((a[:,:,0,:]-a[:,:,1,:])*2*n)
 delta=np.concatenate((y,add[t]))
 src=old[t+'/sources']
 W=w[:,[parents.index(labels[s]) for s in src]]
 assert W.sum(axis=1).min()>0
 v=np.empty((len(m),len(w)))
 for i,arr in enumerate(delta):
  for k in range(0,len(w),256):
   z=W[k:k+256]@arr
   v[i,k:k+256]=.5+.5*np.sign(z).mean(axis=1)
  rows.append([t,m[i],v[i,0],d.loc[(t,m[i]),'C'],len(src)])
 acc.setdefault(labels[t],[]).append(v)
assert len(acc)==38 and len(rows)==71*23
r=pd.DataFrame(rows,columns=['target','method','exact','cached','sources'])
r.to_csv('source_release.csv',index=False)
b=np.mean([np.mean(a,axis=0) for a in acc.values()],axis=0)
out=[]
for name,x in zip(m,b):
 lo,hi=np.percentile(x[1:],[2.5,97.5])
 out.append([name,x[0],lo,hi,hi-lo,np.mean(x[1:]>0.5)])
s=pd.DataFrame(out,columns='method exact lo hi width above_half'.split())
s.to_csv('source_range.csv',index=False)
print('exact differences',sum(abs(r.exact-r.cached)>1e-10),abs(r.exact-r.cached).max())
print(s.sort_values('width').iloc[[0,11,-1]].to_string(index=False))

