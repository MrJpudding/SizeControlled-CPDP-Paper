import sys,numpy as np,pandas as pd
from pathlib import Path
if len(sys.argv)>1:
 p=Path(sys.argv[1]);out=[]
 for r in pd.read_csv(p/'inventory.csv').itertuples(index=False):
  x=np.load(p/(r.pair_id+'.npy'))
  b=x[x[:,0]==1,1:];a=x[x[:,0]!=1];c=a[:,0]==2
  assert b.shape==(1,2) and c.sum()==1
  win=(1+np.sign(b-a[:,1:]))/2
  mn=np.minimum(b[0,0],a[:,1]);mx=np.maximum(b[0,0],a[:,1])
  for rule,e in [('tight',10*mx<=11*mn),('wide',9*mx<=10*mn)]:
   e=e&(mx!=mn)
   for j,m in enumerate(['size','history']):
    out.append([r.pair_id,r.repo,r.cohort,rule,m,len(a),sum(e),int(e[c][0]),win[:,j].sum(),win[e,j].sum(),win[c,j][0]])
 pd.DataFrame(out,columns='id repo cohort rule method n eligible keep all_w eligible_w C'.split()).to_csv('tree_counts.csv',index=False)
d=pd.read_csv('tree_counts.csv')
d['allwin']=d.all_w/d.n;d['eligiblewin']=d.eligible_w/d.eligible
out=[]
for keys,g in d.groupby(['cohort','rule','method']):
 a=g[g.keep==1]
 y=a.groupby('repo')[['allwin','eligiblewin','C']].mean().values
 change=np.diff(y,axis=1)
 z=change[np.random.default_rng(42).integers(len(y),size=(50000,len(y)))].mean(axis=1)
 out.append([*keys,len(a),len(y),g.n.sum(),a.eligible.sum(),*y.mean(axis=0),*np.percentile(z,[2.5,97.5],axis=0).T.ravel()])
s=pd.DataFrame(out,columns='cohort rule method events repos candidates eligible A E C loEA hiEA loCE hiCE'.split())
s.to_csv('tree_summary.csv',index=False)
print(s.round(4).to_string(index=False))
