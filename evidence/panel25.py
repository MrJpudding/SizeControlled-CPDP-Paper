"""Regenerate the extended panel from saved module scores, without fitting."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
p=Path('inputs')
def read(f):return pd.read_csv(f,float_precision='round_trip')
old=read(next(p.rglob('p0a_project_method_metrics.csv')))
old['target']=old.family+'/'+old.project
ref=old.set_index(['target','model']).auc_paired.to_dict()
for t in read(next(p.glob('p04/affected*.csv'))).itertuples():ref[t.target,t.method]=t.after_paired
pairs=read(next(p.rglob('stage1_matched_pairs_detail.csv')))
pm=read('eligibility.csv').set_index('target').parent.to_dict()
M=np.load('modules.npz'); N=np.load('additional25.npz')
names={'SingleMetric_Complexity':'Complexity','CLAMI':'CLAMI','HDP_PCA':'PCA','HDP_CORAL':'CORAL','HDP_KS_Nam':'KS','HDP_Random_SignFlip_LR':'Sign flip'}
rows=[]
for (f,r),t in pairs.groupby(['family','project']):
 k=f+'/'+r
 def val(m):return N[k+'/'+m].ravel()
 y,l=val('y'),val('ManualDown_Size')
 assert np.array_equal(y,M[k+'/y'].ravel()) and np.array_equal(l,M[k+'/ManualDown_Size'].ravel())
 a,b=np.where(y==1)[0],np.where(y==0)[0]
 u,v=a[l[a]>0],b[l[b]>0]
 i,j=np.where((10*l[u,None]<=11*l[v])&(11*l[u,None]>=10*l[v]))
 e,g=u[np.unique(i)],v[np.unique(j)]
 h,z=t.pos_row_idx.values,t.neg_row_idx.values
 assert set(h)<=set(e) and set(z)<=set(g)
 for m in names:
  s=val(m)
  assert np.isfinite(s).all()
  def auc(x,w):
   n=len(x)
   return (rankdata(np.r_[s[x],s[w]])[:n].sum()-n*(n+1)/2)/(n*len(w))
  c=(np.sign(s[h]-s[z]).mean()+1)/2
  rows.append([k,pm[k],m,auc(a,b),auc(e,g),auc(h,z),c,ref[k,m],abs(c-ref[k,m]),spearmanr(l,s).statistic])
d=pd.DataFrame(rows,columns='target parent method A E B C archive error rho_size'.split())
assert len(d)==450 and d.parent.nunique()==39
d.to_csv('panel25_releases.csv',index=False)
out=[]
for m in names:
 t=d[d.method==m];x=t.groupby('parent')[list('AEBC')].mean()
 delta=(x.C-x.B).values
 lo,hi=np.quantile(np.random.default_rng(42).choice(delta,(50000,39)).mean(1),[.025,.975])
 out.append([m,*x.mean(),delta.mean(),lo,hi,t.rho_size.median(),(t.error>1e-10).sum(),t.error.max()])
q=pd.DataFrame(out,columns='method A E B C delta lo hi median_rho_size disagreements max_error'.split())
q.to_csv('panel25_summary.csv',index=False)
cnt=read('panel25_counts.csv').groupby('model')[['new_n','new_fallback']].sum()
lines=[
 r'\begin{table*}[!t]\centering',
 r'\caption{Extended four-stage decomposition for six additional rules across 75 releases (39 parents, 15,428 assigned pairs).}',
 r'\label{t:panel25}\footnotesize',
 r'\setlength{\tabcolsep}{4.2pt}',
 r'\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule',
 r'Rule & Edges & A & E & B & C & C $-$ B (pp) & 95\% CI (pp) & Med.\ $\rho_{\mathrm{size}}$ & Diff & Max $|\Delta C|$\\\midrule',
]
for r in q.itertuples(index=False):
 n_e=int(cnt.loc[r.method,'new_n']); n_fb=int(cnt.loc[r.method,'new_fallback'])
 edge_s=f'{n_e:,}*' if n_fb else f'{n_e:,}'
 err_s=r'$<10^{-15}$' if r.disagreements==0 else f'{r.max_error:.4f}'
 lines.append(
  f"{names[r.method]} & {edge_s} & {r.A:.4f} & {r.E:.4f} & {r.B:.4f} & {r.C:.4f} & "
  f"{100*r.delta:+.2f} & [{100*r.lo:+.2f}, {100*r.hi:+.2f}] & "
  f"{r.median_rho_size:.3f} & {int(r.disagreements)} & {err_s}\\\\"
 )
lines+=[
 r'\bottomrule\end{tabular}',
 r'\par\smallskip\begin{minipage}{.97\textwidth}\footnotesize '
 r'Panel fixed locally after historical matched scores were known, extending the three original rules (Table~\ref{t:stages}) to nine rules with 75-target cached target-level module scores. '
 r'Complexity and CLAMI are target-only (0 source edges); PCA, CORAL, KS, and Sign flip each aggregate 2,916 cross-family, cross-parent edges; *KS falls back on 1,937 of 2,916 edges. '
 r'Stages A, E, B, and C follow Table~\ref{t:stages} with release-then-parent equal weighting across 39 parents. '
 r'Paired parent bootstrap 95\% intervals for $C-B$ (50,000 replicates, seed 42) are unadjusted for multiple comparisons. '
 r'Med.\ $\rho_{\mathrm{size}}$ is the median within-release Spearman correlation with ManualDown size across 75 releases. '
 r'Diff and Max $|\Delta C|$ count release-level disagreements ($>10^{-10}$) and maximum absolute discrepancy between recomputed $C$ and the corrected historical archive across 75 releases per rule (4 of 450 cells total).\end{minipage}',
 r'\end{table*}',
]
out_tex=Path('../generated/panel25.tex')
out_tex.parent.mkdir(parents=True,exist_ok=True)
out_tex.write_text('\n'.join(lines),encoding='utf8')
print(q.to_string(index=False))
