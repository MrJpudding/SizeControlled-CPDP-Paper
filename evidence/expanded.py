"""Recompute all four stages from stored module scores, without refitting."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
def read(path):return pd.read_csv(path,float_precision='round_trip')
p=Path('inputs')
old=pd.concat([read(next(p.rglob('p0a_project_method_metrics.csv'))),read(p/'ext.csv')])
orig={(r.family+'/'+r.project,r.model):r.auc_paired for r in old.itertuples()}
lc=read(next(p.glob('p04/affected*.csv')))
for r in lc.itertuples():orig[r.target,r.method]=r.after_paired
targets=read('eligibility.csv').set_index('target').parent.to_dict()
M=np.load('modules.npz');N=np.load('additional25.npz');Q=np.load('expanded_scores.npz')
P=read(next(p.rglob('stage1_matched_pairs_detail.csv')))
names=read(next(p.glob('p04/legacy_28*.csv'))).set_index('method').mean_39
refit=read('expanded_refits.csv').set_index(['target','method'])
assert len(orig)==2100 and len(refit)==1349 and len(Q.files)==1425
R=[]
for (f,j),g in P.groupby(['family','project']):
 t=f+'/'+j
 y=M[t+'/y'].ravel();l=M[t+'/ManualDown_Size'].ravel()
 a,b=np.flatnonzero(y==1),np.flatnonzero(y==0)
 h,z=g.pos_row_idx.values,g.neg_row_idx.values
 assert (y[h]==1).all() and (y[z]==0).all()
 def eligible(x,v):
  w=np.sort(l[v][l[v]>0])
  return x[(l[x]>0)&(np.searchsorted(11*w,10*l[x])<np.searchsorted(10*w,11*l[x],'right'))]
 e,u=eligible(a,b),eligible(b,a)
 assert set(h)<=set(e) and set(z)<=set(u)
 for m in names.index:
  k=t+'/'+m;src=next(x for x in (M,N,Q) if k in x.files)
  s=src[k].ravel()
  assert s.shape==y.shape and np.isfinite(s).all()
  def auc(i,j):
   r=rankdata(np.r_[s[i],s[j]])
   return (sum(r[:len(i)])-len(i)*(len(i)+1)/2)/(len(i)*len(j))
  c=np.mean((np.sign(s[h]-s[z])+1)/2)
  if (t,m) in refit.index:
   row=refit.loc[t,m]
   assert abs(c-row.C)<1e-12 and abs(orig[t,m]-row.archive)<1e-12
  rho=spearmanr(l,s).statistic if np.ptp(s) and np.ptp(l) else np.nan
  R.append([m,t,targets[t],auc(a,b),auc(e,u),auc(h,z),c,orig[t,m],rho,len(g),sum(s[h]==s[z]),int(src is Q)])
D=pd.DataFrame(R,columns='method target parent A E B C archive rho pairs ties extension'.split())
D['error']=(D.C-D.archive).abs()
D['selection']=D.B-D.A;D['assignment']=D.C-D.B
assert len(D)==2100 and D.extension.sum()==1425 and D.groupby('method').pairs.sum().eq(15428).all()
assert (D.groupby(['method','parent']).archive.mean().groupby('method').mean()-names).abs().max()<1e-12
D.to_csv('expanded_cells.csv',index=False)
idx=np.random.default_rng(42).integers(39,size=(50000,39))
S=[]
for name,t in D.groupby('method'):
 x=t.groupby('parent')[['A','E','B','C','selection','assignment','archive']].mean()
 assert len(x)==39
 row=dict(method=name,extension=t.extension.max(),rho=t.rho.median(),absrho=t.rho.abs().median(),defined=t.rho.count(),ties=t.ties.sum(),diff=(t.error>1e-10).sum(),maxerr=t.error.max(),**x.mean().to_dict())
 for key in ('selection','assignment','C'):
  row[key+'_lo'],row[key+'_hi']=np.quantile(x[key].values[idx].mean(axis=1),[.025,.975])
 S.append(row)
S=pd.DataFrame(S)
S.to_csv('expanded_estimates.csv',index=False)
for name,d in [('all',S),('additional',S[S.extension==1])]:
 print(name,'selection dominates',sum(d.selection.abs()>d.assignment.abs()),'selection loss',sum(d.selection<0),'archive disagreements',d['diff'].sum(),'rank association',spearmanr(d.absrho,-d.selection).statistic)
 print(d[['method','A','B','C','selection','assignment','rho','diff']].round(4).to_string(index=False))
lines=[r'\begin{table*}[tp]\centering\footnotesize',
r'\caption{Fixed-score decomposition for the other 19 implementations. Each target parent receives equal weight. Differences and unadjusted 95\% parent bootstrap intervals are in percentage points.}',
r'\label{t:expanded}\setlength{\tabcolsep}{4pt}',
r'\begin{tabular}{@{}lrrrrrrrr@{}}\toprule',
r'Implementation & $A$ & $E$ & $B$ & $C$ & Selection $B-A$ & Assignment $C-B$ & Median $\rho$ & Changed\\\midrule']
for r in S[S.extension==1].sort_values('selection').itertuples():
 label=r.method[4:].replace('_',' ').replace('FedCPDP','FedCPDP proxy').replace('TSEL','TSEL proxy')
 def ci(x):return f'{100*getattr(r,x):+.2f} [{100*getattr(r,x+"_lo"):+.2f}, {100*getattr(r,x+"_hi"):+.2f}]'
 lines.append(f'{label} & {r.A:.4f} & {r.E:.4f} & {r.B:.4f} & {r.C:.4f} & {ci("selection")} & {ci("assignment")} & {r.rho:+.3f} & {r.diff}'+r'\\')
lines += [r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize Rows are ordered by the selection contrast. Median $\rho$ is the signed within-release Spearman correlation with size over releases where both variables vary. Changed counts releases where recomputed $C$ differs from the corrected archive by more than $10^{-10}$. All refits remain in the analysis. The four Lucene releases use the corrected score vectors. Intervals condition on fitted scores and the source library.\end{minipage}',r'\end{table*}']
Path('../generated/expanded.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
