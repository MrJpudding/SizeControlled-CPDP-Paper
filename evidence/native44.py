"""Coverage and paired protocol contrasts. Run in evidence/ with Python -B."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
d=pd.read_csv('native44_index.csv')
k=pd.read_csv('ks_edges42.csv')
assert d[['source','target']].equals(k[['source','target']])
p=pd.read_csv('eligibility.csv',index_col=0).parent
assert len(d)==2916 and set(zip(d.source,d.target))=={(s,t) for s in p.index for t in p.index if s.partition('/')[0]!=t.partition('/')[0] and p[s]!=p[t]}
assert np.array_equal(d.id,np.arange(len(d)))
d['fallback']=k.ks_fallback
m=np.load('modules.npz')
z=np.load('native44.npz')
pairs=pd.read_csv(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
cached=np.load('source_ranks38.npz')
ks=list(cached['__methods__']).index('HDP_KS_Nam')
edges=[];rel=[]
def wins(x):
 def auc(pos,neg):
  n=len(pos)
  return (rankdata(np.r_[x[pos],x[neg]])[:n].sum()-n*(n+1)/2)/(n*len(neg))
 return np.array([auc(i,j),auc(e,h),auc(u,v),.5+.5*np.sign(x[u]-x[v]).mean()])
for (f,name),g in pairs.groupby(['family','project']):
 t=f+'/'+name
 y=m[t+'/y'].ravel()
 l=m[t+'/ManualDown_Size'].ravel()
 n=len(y)
 i,j=np.flatnonzero(y==1),np.flatnonzero(y==0)
 def eligible(a,b):
  sl=np.sort(l[b])
  return a[np.searchsorted(sl*11,l[a]*10)<np.searchsorted(sl*10,l[a]*11,side='right')]
 e,h=eligible(i,j),eligible(j,i)
 u,v=g.pos_row_idx.values,g.neg_row_idx.values
 assert set(u)<=set(e) and set(v)<=set(h)
 sources=list(cached[t+'/sources'])
 endpoints=cached[t+'/ranks'][ks]
 acc={x:[] for x in ['author','adapted_shared','adapted_all']}
 for r in d[d.target==t].itertuples():
  q=z['k%d'%r.id].astype('int64')
  np.testing.assert_allclose(q[[u,v]]/(2*n),endpoints[sources.index(r.source)],rtol=0,atol=1e-12)
  assert np.array_equal(q,rankdata(q)*2)
  acc['adapted_all'].append(q)
  assert bool(r.nmatch)==('p%d'%r.id in z)
  if r.nmatch:
   x=z['p%d'%r.id]
   assert len(x)==n and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
   a=(rankdata(x)*2).astype('int64')
   acc['author'].append(a);acc['adapted_shared'].append(q)
   edges.append([r.id,r.source,t,r.fallback,r.nmatch,int(np.ptp(a)==0),*wins(a),*wins(q)])
 for label,x in acc.items():
  assert len(x)>0
  for regime,yhat in [('single',np.mean([wins(w) for w in x],axis=0)),('ensemble',wins(np.sum(x,axis=0)))]:
   rel.append([t,p[t],label,regime,len(x),len(u),*yhat])
pd.DataFrame(edges,columns='id source target fallback matches constant A E B C adapted_A adapted_E adapted_B adapted_C'.split()).to_csv('native44_edges.csv',index=False)
r=pd.DataFrame(rel,columns='target parent model regime sources pairs A E B C'.split())
assert len(r)==450 and r.parent.nunique()==39
r.to_csv('native44_releases.csv',index=False)
r['B-A']=r.B-r.A
r['C-B']=r.C-r.B
cols=['A','E','B','C','B-A','C-B']
out=[]
ix=np.random.default_rng(42).integers(39,size=(50000,39))
for regime,g in r.groupby('regime'):
 a={k:v.groupby('parent')[cols].mean().sort_index() for k,v in g.groupby('model')}
 a['author_minus_shared']=a['author']-a['adapted_shared']
 a['shared_minus_all']=a['adapted_shared']-a['adapted_all']
 for key,t in a.items():
  for metric,x in t.items():
   out.append([regime,key,metric,x.mean(),*np.quantile(x.values[ix].mean(axis=1),[.025,.975])])
s=pd.DataFrame(out,columns='regime model metric estimate lo hi'.split())
s.to_csv('native44_summary.csv',index=False)
print(s[(s.metric=='C')|((s.model=='author')&(s.metric.isin(['B-A','C-B'])))].to_string(index=False))
print('constant predictions:',sum(x[5] for x in edges))
# Additional paired diagnostics; the original 28-entry panel remains frozen.
base=pd.read_csv('eligibility.csv').set_index('target')
c=pd.read_csv('decomposition.csv',usecols=['target','model','C']).pivot(index='target',columns='model',values='C')
base['target_rank']=c['TargetOnly_MeanRank']
base['LR']=c['HDP_Random_LR']
assert base[['target_rank','LR']].notna().all().all()
sets={}
for (reg,mod),g in r.groupby(['regime','model']):
 sets[reg+'_'+mod]=g.set_index('target').C
w=pd.DataFrame(sets).join(base[['parent','target_rank','LR']])
w['interaction']=(w.ensemble_author-w.ensemble_adapted_shared)-(w.single_author-w.single_adapted_shared)
w['ens_gap']=w.ensemble_author-w.ensemble_adapted_shared
w['single_gap']=w.single_author-w.single_adapted_shared
w['ens_vs_rank']=w.ensemble_author-w.target_rank
w['ens_vs_lr']=w.ensemble_author-w.LR
w['ens_vs_full']=w.ensemble_author-w.ensemble_adapted_all
w['single_vs_full']=w.single_author-w.single_adapted_all
w['ens_minus_single']=w.ensemble_author-w.single_author
w['n']=r.groupby('target').pairs.first()
y=w.groupby('parent').mean()
y['n']=w.groupby('parent').n.sum()
y.to_csv('native44_parents.csv')
assert abs(y.target_rank.mean()-0.5339251585358973)<1e-12 and abs(y.LR.mean()-0.5375563976068773)<1e-12
checks=[]
for scope,g in [('all',y),('min3',y[y.n>=3]),('min10',y[y.n>=10]),('no_prop',y.drop(base.loc['PROMISE/prop-1','parent']))]:
 for metric in ['interaction','ens_gap','single_gap','ens_vs_rank','ens_vs_lr','ens_vs_full','single_vs_full','ens_minus_single']:
  x=g[metric].values
  loo=(x.sum()-x)/(len(x)-1)
  ci=np.quantile(np.random.default_rng(42).choice(x,(50000,len(x))).mean(axis=1),[.025,.975])
  checks.append([scope,metric,len(x),x.mean(),*ci,loo.min(),loo.max(),sum(x>1e-12),sum(x< -1e-12)])
o=pd.DataFrame(checks,columns='scope metric parents estimate lo hi loo_min loo_max positive negative'.split())
o.to_csv('native44_checks.csv',index=False)
print(o[(o.scope=='all')|(o.metric=='ens_gap')].to_string(index=False))
print('minimum support',r.sources.min())
# Main-text table is generated solely from the paired results above.
stats=s.set_index(['regime','model','metric'])
def ci(row):
 return '$%+.2f$ [$%+.2f$, $%+.2f$]'%tuple(100*row[j] for j in ['estimate','lo','hi'])
table=[r'\begin{table*}[!t]\centering',
r'\caption{HDP on the same 1,645 source--target edges. Source aggregation changes the gap between implementations.}\label{t:hdpcompare}',
r'\footnotesize\setlength{\tabcolsep}{4pt}',
r'\begin{tabular}{@{}llrrrrrr@{}}\toprule',
r'Source aggregation & Implementation & $A$ & $E$ & $B$ & $C$ & $B-A$ (pp, 95\% CI) & $C-B$ (pp, 95\% CI)\\\midrule']
for reg,label in [('single','Mean of source scores'),('ensemble','Rank ensemble')]:
 for mod,name in [('adapted_shared','Adapted KS'),('author','Author HDP')]:
  vals=[format(stats.loc[(reg,mod,j),'estimate'],'.4f') for j in 'AEBC']
  vals.extend(ci(stats.loc[(reg,mod,j)]) for j in ['B-A','C-B'])
  table.append(' & '.join([label if mod=='adapted_shared' else '',name]+vals)+r'\\')
 if reg=='single':table.append(r'\midrule')
table.extend([r'\bottomrule\end{tabular}',
r'\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize The first block averages concordances after evaluating each source separately. The second averages module ranks before computing concordance. Both use the same 75 targets, 39 target parents and 15,428 matched pairs. Intervals use 50,000 paired target-parent bootstrap draws without multiplicity adjustment. The rank ensemble is our extension to the author code.\end{minipage}\end{table*}'])
Path('../generated/native44.tex').write_text('\n'.join(table)+'\n',encoding='utf8')
