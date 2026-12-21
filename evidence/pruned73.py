"""Label-blind exclusion of repeated cleaned feature vectors. Fixed and refitted score panels."""
from pathlib import Path
from scipy.stats import rankdata
import pandas as pd,numpy as np
from features37 import build_balanced_pairs_fast
d=pd.read_csv('lineage68.csv').set_index('target')
m=np.load('modules.npz');old=np.load('library72.npz')
a=np.load('pruned73.npz');fg=np.load('feature_groups.npz')
freq=np.bincount(np.concatenate([a[t+'/group'] for t in d.index]))
targets=[];eligible=set();keeps={}
for t in d.index:
 g=a[t+'/group'];loc=m[t+'/ManualDown_Size'].ravel();y=m[t+'/y'].ravel()
 assert len(g)==len(y)==len(loc)
 assert np.unique(np.stack([g,loc]),axis=1).shape[1]==np.unique(fg[t]).size==np.unique(np.stack([g,loc,fg[t].ravel()]),axis=1).shape[1],t
 keep=freq[g]==1
 keeps[t]=keep
 ny=int(y[keep].sum())
 if min(ny,keep.sum()-ny)>=2:eligible.add(t)
 h,k=build_balanced_pairs_fast(loc[keep],y[keep])
 assert np.array_equal(h,a[t+'/pos']) and np.array_equal(k,a[t+'/neg']),t
 assert len(h)==len(k) and np.unique(np.r_[h,k]).size==2*len(h)
 assert np.sign(loc[keep][h]-loc[keep][k]).sum()==0
 targets.append([t,d.parent[t],len(g),int(keep.sum()),ny,len(h),int(t in eligible)])
f=pd.DataFrame(targets,columns='target parent original kept positive pairs source'.split())
assert f.kept.sum()==50354 and f.pairs.sum()==9106 and len(eligible)==74 and (f.pairs>0).sum()==73
f.to_csv('coverage73.csv',index=False)
print(f.groupby(f.target.str.split('/').str[0])[['original','kept','positive','pairs']].sum())
print(f.query('pairs==0'))
out=[]
base=pd.read_csv('cells72.csv').query("weight=='dataset'").set_index(['target','method','pool'])
for row in f.query('pairs>0').itertuples():
 t=row.target
 keep=keeps[t];y=m[t+'/y'].ravel()[keep];l=m[t+'/ManualDown_Size'].ravel()[keep]
 h,k=a[t+'/pos'],a[t+'/neg']
 x,z=np.flatnonzero(y==1),np.flatnonzero(y==0)
 def support(i,j):
  b=np.sort(l[j])
  return i[np.searchsorted(11*b,10*l[i])<np.searchsorted(10*b,11*l[i],'right')]
 e,u=support(x,z),support(z,x)
 src=list(a[t+'/sources'])
 assert set(src)=={s for s in eligible if d.parent[s]!=row.parent}
 orig=list(old[t+'/sources']);available=np.array([orig.index(s) for s in src])
 new=a[t+'/ranks'].astype('int64')
 assert new.shape==(2,len(src),len(y)) and np.all(new.sum(axis=2)==len(y)*(len(y)+1))
 fixed=old[t+'/ranks'][:,available][:,:,keep].astype('int64')
 for pool,mask in [('cross',np.array([d.family[s]!=d.family[t] for s in src])),('all',np.ones(len(src),bool))]:
  for j,method in enumerate(['HDP_PCA','HDP_CORAL']):
   ref=base.loc[(t,method,pool)]
   out.append([t,row.parent,method,pool,'original',ref.sources,*[ref[v] for v in 'AEBC']])
   for tag,mat in [('restricted',fixed),('refit',new)]:
    scores=mat[j,mask].sum(0)
    def auc(i,r):
     v=rankdata(np.r_[scores[i],scores[r]])
     return (v[:len(i)].sum()-len(i)*(len(i)+1)/2)/(len(i)*len(r))
    out.append([t,row.parent,method,pool,tag,mask.sum(),auc(x,z),auc(e,u),auc(h,k),np.mean(.5+.5*np.sign(scores[h]-scores[k]))])
cells=pd.DataFrame(out,columns='target parent method pool stage edges A E B C'.split())
assert len(cells)==876 and cells.parent.nunique()==39
cells.to_csv('cells73.csv',index=False,float_format='%.13g')
idx=np.random.default_rng(42).integers(39,size=(50000,39))
rows=[]
for (method,pool),v in cells.groupby(['method','pool']):
 orig=v[v.stage=='original'].groupby('parent').C.mean()
 for stage,w in v.groupby('stage'):
  c=w.groupby('parent')[list('AEBC')].mean()
  diff=c.C-orig
  lo,hi=np.percentile(diff.values[idx].mean(1),[2.5,97.5])
  rows.append([method,pool,stage,int(w.edges.sum()),*c.mean().values,diff.mean(),lo,hi])
o=pd.DataFrame(rows,columns='method pool stage edges A E B C delta low high'.split())
o.to_csv('summary73.csv',index=False,float_format='%.13g')
print(o.round(5).to_string(index=False))


incidence=np.bincount(np.concatenate([np.unique(a[t+'/group']) for t in d.index]))
assert (len(freq),(freq>1).sum(),(incidence>1).sum(),freq[incidence>1].sum())==(67033,16679,2697,22838)
assert f[f.pairs>0].kept.sum()==49950 and d.loc[f.loc[f.pairs>0,'target'],'pairs'].sum()==15384
assert (abs(o.B-o.A)>abs(o.C-o.B)).all()
lines=[r'\begin{table*}[tp]\centering\footnotesize',
 r'\caption{Excluding every repeated predictor vector. All rows use the same 73 target datasets from 39 parents. Original uses 15,384 pairs. The two reduced panels share 9,106 new matches. Changes in $C$ are relative to Original for that rule and source pool.}\label{t:pruned73}',
 r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrrr@{}}\toprule',
 r'Rule & Pool & Scores & Edges & $A$ & $E$ & $B$ & $C$ & Change in pp [95\% CI]\\\midrule']
for rule in ['HDP_PCA','HDP_CORAL']:
 for pool in ['cross','all']:
  if rule!='HDP_PCA' or pool!='cross':lines.append(r'\midrule')
  for st,label in [('original','Original'),('restricted','Reused'),('refit','Refitted')]:
   z=o[(o.method==rule)&(o.pool==pool)&(o.stage==st)].iloc[0]
   first=st=='original'
   lines.append(' & '.join([rule[4:] if first else '',('Cross' if pool=='cross' else 'Both') if first else '',label,f'{z.edges:,}',*[f'{z[k]:.4f}' for k in 'AEBC'],'--' if first else f'{z.delta*100:+.2f} [{z.low*100:+.2f}, {z.high*100:+.2f}]'])+r'\\')
lines.extend([r'\bottomrule\end{tabular*}\par\smallskip',
r'\begin{minipage}{.97\textwidth}\footnotesize Cross excludes same-family sources. Both includes them. Source datasets carry equal weight within each target and never share its parent. Reused averages the original ranks of the remaining sources on surviving rows. Refitted repeats the transformations and fits on reduced inputs. Intervals resample target parents jointly, conditional on these inputs.\end{minipage}\end{table*}'])
Path('../generated/pruned73.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
