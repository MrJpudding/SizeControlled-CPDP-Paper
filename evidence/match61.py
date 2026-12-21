"""Post hoc sensitivity. Run in evidence/. Scores stay fixed throughout."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
M,N,Q=[np.load(k+'.npz') for k in ('modules','additional25','expanded_scores')]
ref=pd.read_csv('expanded_cells.csv')
p=pd.read_csv(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
rng=np.random.default_rng(2026)
red=[];bins=[];scores=[];protocol=[];matches=[]
def draw(ix,label):
 out=np.tile(ix,(1000,1))
 for x in np.unique(l[ix]):
  at=np.flatnonzero(l[ix]==x)
  pool=np.flatnonzero((l==x)&(y==label))
  if len(pool)>1:out[:,at]=rng.permuted(np.broadcast_to(pool,(1000,len(pool))),axis=1)[:,:len(at)]
 return out
def match(i,j):
 # Lexicographic row order before stable relative-distance sort, as in original_match.
 d=l[i]-l[j];frac=np.abs(d)/np.minimum(l[i],l[j])
 used=np.zeros(len(l),bool);sel=[]
 def valid(k):return not used[i[k]] and not used[j[k]]
 def take(k):
  used[i[k]]=used[j[k]]=True
  sel.append(k)
 for k in np.flatnonzero(d==0):
  if valid(k):take(k)
 def order(mask):
  z=np.flatnonzero(mask&~used[i]&~used[j])
  return z[np.argsort(frac[z],kind='stable')]
 low=iter(order(d<0))
 for k in order(d>0):
  if not valid(k):continue
  h=next((h for h in low if valid(h) and i[h]!=i[k] and j[h]!=j[k]),None)
  if h is None:break
  take(k);take(h)
 assert np.sign(d[sel]).sum()==0 and used.sum()==2*len(sel)
 return i[sel],j[sel],used
for (f,r),z in p.groupby(['family','project']):
 t=f+'/'+r;g=ref[ref.target==t];par=g.parent.iloc[0]
 def get(k):return M[t+'/'+k].ravel()
 l=get('ManualDown_Size').astype('int64');y=get('y')
 assert np.array_equal(l,get('ManualDown_Size'))
 S=np.stack([get(k) for k in ('ManualDown_Size','TargetOnly_MeanRank','HDP_Random_LR')])
 a,b=z.pos_row_idx.values,z.neg_row_idx.values
 R=draw(a,1);U=draw(b,0)
 for name,v in zip(['TargetOnly_MeanRank','HDP_Random_LR'],S[1:]):
  red.append([name,t,par,len(a),*(.5+.5*np.sign(v[R]-v[U]).mean(1))])
 pos=np.flatnonzero((l>0)&(y==1));neg=np.flatnonzero((l>0)&(y==0))
 for w in [5,10,20]:
  left=[];right=[]
  for block in range(0,len(pos),128):
   ix=pos[block:block+128];u=l[ix,None];v=l[neg]
   x,h=np.where(100*np.maximum(u,v)<=(100+w)*np.minimum(u,v))
   left.append(ix[x]);right.append(neg[h])
  i=np.concatenate(left);j=np.concatenate(right)
  I,J,used=match(i,j)
  if w==10:
   assert np.array_equal(I,a) and np.array_equal(J,b),t
  matches.extend((w,t,k,h) for k,h in zip(I,J))
  degree=np.bincount(i,minlength=len(l))+np.bincount(j,minlength=len(l))
  for label in [1,0]:
   sel=y==label
   for c,num in zip(*np.unique(degree[sel],return_counts=True)):
    bins.append([w,t,par,label,c,num,int(sum(sel&used&(degree==c)))])
  def record(key,x,h,weight=None):
   if len(x):
    acc=[np.average(.5+.5*np.sign(v[x]-v[h]),weights=weight) for v in S]
    protocol.append([w,t,par,key,len(x),*acc,acc[2]-acc[1]])
  record('assigned',I,J)
  record('raw',i,j)
  diff=l[i]-l[j]
  record('exact',i[diff==0],j[diff==0])
  n0,n1,n2=[int(np.count_nonzero(d)) for d in (diff==0,diff>0,diff<0)]
  if (n1 and n2) or n0==len(i):
   weights=np.ones(len(i))
   if n1 and n2:
    weights[diff>0]=(n1+n2)/(2*n1)
    weights[diff<0]=(n1+n2)/(2*n2)
   record('balanced',i,j,weights)
  if not len(I):continue
  for row in g.itertuples():
   key=t+'/'+row.method
   v=next(o[key].ravel() for o in (M,N,Q) if key in o.files)
   n=len(I);B=(rankdata(np.r_[v[I],v[J]])[:n].sum()-n*(n+1)/2)/(n*n)
   C=.5+.5*np.sign(v[I]-v[J]).mean()
   if w==10:assert abs(B-row.B)+abs(C-row.C)<1e-10
   scores.append([w,t,par,row.method,n,row.A,B,C,B-row.A,C-B])
def save(data,cols,name):
 x=pd.DataFrame(data,columns=cols.split())
 x.to_csv(name+'61.csv',index=False)
 return x
save(matches,'width target pos neg','pairs')
b=save(bins,'width target parent label degree modules retained','degree')
s=save(scores,'width target parent method n A B C selection assignment','cells')
q=save(protocol,'width target parent protocol edges size rank lr gap','protocol')
assert np.allclose(q[q.protocol=='balanced']['size'],.5)
assert q.query("width==10 and protocol=='raw'").edges.sum()==5981695
rd=pd.DataFrame(red,columns=['model','target','parent','n',*range(1000)])
def aggregate(a):return a.groupby(['model','parent'])[list(range(1000))].mean()
old=pd.read_csv('redraw.csv').set_index(['model','parent'])
assert np.max(abs(aggregate(rd).values-old.loc[aggregate(rd).index].values))<1e-12
r=rd[rd.model=='HDP_Random_LR'].set_index('target')
delta=r[list(range(1000))]-rd[rd.model=='TargetOnly_MeanRank'].set_index('target')[list(range(1000))]
by=delta.groupby(r.parent).mean()
dist=pd.DataFrame(dict(parent=by.mean(),release=delta.mean(),pair=delta.mul(r.n,axis=0).sum()/r.n.sum()))*100
assert (dist.parent<0).sum()==287
dist.to_csv('draws61.csv',index_label='draw')
loo=[]
for par in by.index:
 h=delta[r.parent!=par]
 for unit,v in [('parent',by.drop(par).mean()),('release',h.mean()),('pair',h.mul(r.n.loc[h.index],axis=0).sum()/r.n.loc[h.index].sum())]:
  loo.append([par,unit,len(h),r.n.loc[h.index].sum(),(v< -1e-12).sum(),*v.quantile([.025,.5,.975]).mul(100)])
save(loo,'omitted unit releases pairs reversals low median high','loo')
print(dist.describe(percentiles=[.025,.5,.975]),(dist< -1e-12).sum())

