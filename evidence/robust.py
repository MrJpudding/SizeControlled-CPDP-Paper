import pandas as pd,numpy as np
from scipy.stats import rankdata
d=pd.read_csv('expanded_cells.csv')
names=pd.read_csv('inputs/p04/legacy_28methods_39parents_2916edges.csv').set_index('method')
idx=np.random.default_rng(42).integers(39,size=(50000,39))
w=np.array([np.bincount(x,minlength=39) for x in idx])/39
def matrix(g):
 return g.groupby(['parent','method'])[['selection','assignment']].mean().unstack().values.reshape(39,2,28)*100
def gap(q):return abs(q[...,0,:])-abs(q[...,1,:])
x=matrix(d);point=gap(x.mean(0));bs=gap((w@x.reshape(39,-1)).reshape(-1,2,28))
loo=gap((x.sum(0)-x)/38)
u=d.copy();u[['selection','assignment']]=u[['selection','assignment']].abs()
r=pd.DataFrame(dict(gap=point,lo=np.percentile(bs,2.5,0),hi=np.percentile(bs,97.5,0),n_loo=(loo>0).sum(0),release_abs=gap(matrix(u).mean(0)),parent_abs=gap(abs(x).mean(0))),index=names.index)
r.to_csv('robust_gap.csv')
print(r.min(),r.idxmin(),(loo>0).all(1).sum())
for keep in [names.index,names.index[~names.index.str.contains('FedCPDP|TSEL')],names.query("family=='core'").index,names.query("family=='core' and n_edges_used>0").index]:
 i=names.index.get_indexer(keep)
 print(len(i),[(point[i]>v).sum() for v in (0,1,2,5)],(bs[:,i]>0).all(1).mean(),np.percentile((bs[:,i]>0).sum(1),[2.5,50,97.5]),(r.loc[keep].lo>0).sum())
q=pd.read_csv('matching25_pairs.csv')
f=pd.read_csv('matching33_pairs.csv')
M,N,Q=[np.load(p+'.npz') for p in ['modules','additional25','expanded_scores']]
rows=[];dirs=[]
for t,g in d.groupby('target'):
 choices={k:(z.pos_row_idx.values,z.neg_row_idx.values) for k,z in q[q.target==t].groupby('scheme')}
 z=f[f.target==t]
 for k in ['base','shuf42']:choices['fixed_'+k]=(z.pos_row_idx.values,z[k+'_neg_row_idx'].values)
 l=M[t+'/ManualDown_Size'].ravel();y=M[t+'/y'].ravel()
 for a in g.itertuples():
  m=a.method;key=t+'/'+m
  s=next(o[key].ravel() for o in (M,N,Q) if key in o.files)
  for k,(i,j) in choices.items():
   n=len(i);b=(rankdata(np.r_[s[i],s[j]])[:n].sum()-n*(n+1)/2)/(n*n)
   c=(np.sign(s[i]-s[j]).mean()+1)/2
   if k=='assigned_C':assert abs(b-a.B)+abs(c-a.C)<1e-10
   rows.append([t,a.parent,m,k,b-a.A,c-b])
  def strata(i,j):
   count=np.zeros(3);win=count.copy()
   for h in range(0,len(i),128):
    v=i[h:h+128,None]
    code=(1+np.sign(l[v].astype(float)-l[j])).astype(int).ravel()
    count+=np.bincount(code,minlength=3)
    win+=np.bincount(code,weights=(1+np.sign(s[v]-s[j])).ravel()/2,minlength=3)
   return count/count.sum(),win/np.maximum(count,1)
  p,h=strata(np.where(y==1)[0],np.where(y==0)[0]);v,z1=strata(*choices['assigned_C'])
  mix=(v-p)@h;within=v@(z1-h)
  assert abs(mix+within-a.selection)<1e-9
  dirs.append([t,a.parent,m,mix,within,*p,*v,*h,*z1])
df=pd.DataFrame(rows,columns='target parent method scheme selection assignment'.split())
df.to_csv('robust_match.csv',index=False)
for k,g in df.groupby('scheme'):
 a=gap(matrix(g).mean(0)); print(k,(a>0).sum(),a.min(),names.index[a<=0].tolist())
e=pd.DataFrame(dirs,columns='target parent method mix within p0 p1 p2 v0 v1 v2 h0 h1 h2 z0 z1 z2'.split())
e.to_csv('robust_mix.csv',index=False)
z=e.groupby(['parent','method']).mean(numeric_only=True).groupby('method').mean()
print(z[['mix','within']].mul(100).round(2).to_string())
