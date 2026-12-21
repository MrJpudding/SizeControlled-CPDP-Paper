from pathlib import Path
import numpy as np,pandas as pd
read=lambda p:pd.read_csv(p,float_precision='round_trip')
df=read('window_pairs.csv');cnt=read('window_counts.csv')
assert len(df)==3840 and len(cnt)==1760
assert not cnt.duplicated(['model','cohort','pair_id','side']).any()
assert not df.duplicated(['model','head','condition','view','pair_id']).any()
assert (cnt.windows>=1).all() and (cnt.with_specials<=1024*cnt.windows).all()
df['win']=np.where(df.sb-df.sc>1e-12,1.,np.where(df.sc-df.sb>1e-12,0.,.5))
base=read('budget53_pairs.csv').set_index(['model','head','pair_id'])
rows=[]
for key,d in df.groupby(['model','head','condition']):
 model,head,c=key
 pivot=d.pivot(index=['cohort','repo','pair_id'],columns='view',values='win').reset_index()
 assert len(pivot)==240
 assert all(base.loc[model,head,r.pair_id].repo==r.repo for r in pivot.itertuples())
 assert set(pivot.pair_id)==set(cnt.loc[(cnt.model==model)&(cnt.cohort!='dev21'),'pair_id'])
 for panel,k in [('holdout1',8),('holdout2',16),('pooled',24)]:
  a=pivot if panel=='pooled' else pivot[pivot.cohort==panel]
  x=a.groupby('repo')[['first','all']].mean()
  assert len(x)==k and len(a)==10*k
  diff=x['all']-x['first']
  ix=np.random.default_rng(42).integers(k,size=(50000,k))
  lo,hi=np.quantile(diff.to_numpy()[ix].mean(axis=1),[.025,.975])
  # Exact two-sided sign flip of repository differences in half-win units.
  steps=np.rint(diff.to_numpy()*20).astype(int)
  assert np.max(abs(diff.to_numpy()*20-steps))<1e-10
  dist={0:1}
  for delta in steps:
   new={}
   for v,count in dist.items():
    for v2 in (v+delta,v-delta):new[v2]=new.get(v2,0)+count
   dist=new
  assert sum(dist.values())==2**k
  exact=sum(n for a1,n in dist.items() if abs(a1)>=abs(steps.sum()))/2**k
  rows.append([*key,panel,x['first'].mean(),x['all'].mean(),diff.mean(),lo,hi,(a['all']>a['first']).sum(),(a['all']<a['first']).sum(),(a['all']==.5).sum(),(a['first']==.5).sum(),exact])
r=pd.DataFrame(rows,columns='model head condition cohort first_window all_windows difference lo hi improved worsened ties_all ties_first exact'.split())
for _,g in r.groupby('cohort'):
 assert len(g)==8
 s=g.exact.sort_values()
 r.loc[s.index,'holm']=np.minimum(1,np.maximum.accumulate(s.values*np.arange(8,0,-1)))
r.to_csv('window_estimates.csv' ,index=False)
t=r[r.cohort=='pooled']
print(t.round(5).to_string(index=False))
print(cnt[cnt.cohort!='dev21'].groupby('model').windows.agg(['max','median','sum',lambda v:sum(v>1)]))
lines=[r'\begin{table}[tp]\centering\footnotesize',
r'\caption{First window versus all windows on the same 240 pairs. Gains and losses count pairs whose credit increased or decreased.}',
r'\label{t:windows}\setlength{\tabcolsep}{2.7pt}',
r'\begin{tabular}{@{}llrrrc@{}}\toprule',
r'Head & Fit & First & All & Difference [95\% CI], pp & $+/-$\\\midrule']
for m,a in t.groupby('model'):
 lines.append(r'\multicolumn{6}{@{}l}{\emph{'+('Jina-Code-v2' if m.startswith('jina') else 'Qwen2.5-Coder-1.5B')+r'}}\\')
 for s in a.itertuples():
  lines.append(('Linear' if s.head=='linear' else 'MLP')+' & '+('Base' if s.condition=='base' else r'$R{+}P$')+f' & {s.first_window:.3f} & {s.all_windows:.3f} & {100*s.difference:+.2f} [{100*s.lo:+.2f}, {100*s.hi:+.2f}] & {s.improved}/{s.worsened}'+r'\\')
lines+= [r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{.98\linewidth}\footnotesize Equal weight per repository. Intervals use the same resampled repositories for both conditions (50,000 draws). The eight pooled tests use Holm adjustment. All windows cover the supplied tokens with attention confined to each window.\end{minipage}',r'\end{table}']
Path('../generated/windows.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
