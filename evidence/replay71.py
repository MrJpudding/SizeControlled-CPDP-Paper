"""Timestamp and input audit. Read only released score and time tables."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import rankdata
def read(p):return pd.read_csv(p,float_precision='round_trip').set_index('pair_id')
d=read('times71.csv')
h=read('history39_pairs.csv').loc[d.index]
assert len(d)==d.index.nunique()==240 and (d.groupby('repo').size()==10).all()
assert h[['cohort','repo','parent_ts']].equals(d[['cohort','repo','parent_ts']])
assert d.shallow.all() and (d.parent_ts<=d.event_ts).all() and d.filter(like='future_clock').sum().sum()==0
d['event_day']=pd.to_datetime(d.event_ts,unit='s',utc=True).dt.strftime('%Y-%m-%d')
assert (d.recorded_date!=d.event_day).sum()==18
tie=h.is_locked_tie.astype(bool)
assert tie.sum()==39 and tie.equals(h.locked_hist==.5)
ctl=pd.read_csv('controls64.csv')
for side in ('buggy','clean'):
 old=ctl[ctl.side==side].set_index('pair_id')
 assert set(old.index)==set(d.index[tie])
 assert (old.visible==d.loc[old.index,'visible_'+side]).all()
 assert (d['visible_'+side]>=h['commits_'+side]).all()
def win(x):return (1+np.sign(x))/2
d['history']=h.locked_hist
d['visible']=win(d.visible_buggy-d.visible_clean)
d['visible_tie']=d.visible.where(tie,d.history)
assert list(d.visible[tie].value_counts().reindex([1,.5,0]))==[15,13,11]
assert d.visible[h.locked_tie_stratum=='zero'].sum()==10
print('zero/positive',d[tie].groupby(h.locked_tie_stratum).visible.agg(['sum','size']))
print('timing',d.elapsed_ms[tie].median(),d.elapsed_ms[tie].sum())
scores={}
w=pd.concat([read(f'src/v17_3_en/data/primary_5seed_gelu_holdout{k}_pairs.csv') for k in [8,2]]).loc[d.index]
assert (w.cb==h.locked_cb).all() and (w.cc==h.locked_cc).all()
scores['Flash']=(w.bidir_score,w.fusion)
for name,key in [('Astra','astra'),('Opus','claude')]:
 p=read('inputs/phase3/pair_scores_pooled24_'+key+'.csv').loc[d.index]
 scores[name]=(p.pair_score,p.fusion_win)
d['cb']=w.cb
d['cc']=w.cc
for name,(j,_) in scores.items():d[name]=j
policies=['batch','recorded','event','parent','earlier','single']
trace=[]
for repo,g in d.groupby('repo'):
 for i,r in g.iterrows():
  self=g.index==i
  for policy,mask in zip(policies,[g.index.notna(),g.recorded_date<=r.recorded_date,g.event_ts<=r.event_ts,g.parent_ts<=r.parent_ts,(g.event_ts<r.parent_ts)|self,self]):
   v=g[mask];n=len(v);idx=list(v.index).index(i)
   later_parent=int((v.parent_ts>r.parent_ts).sum())
   later_event=int(((v.event_ts>=r.parent_ts)&(v.index!=i)).sum())
   trace.append([i,policy,n-1,later_parent,later_event,'|'.join(v.index[v.index!=i])])
   for name in scores:
    total=rankdata(np.r_[v.cb,v.cc])+rankdata(np.r_[v[name],100-v[name]])
    d.loc[i,name+'_'+policy]=win(total[idx]-total[n+idx])
tr=pd.DataFrame(trace,columns='pair_id policy peers later_parent other_event_not_before_parent peer_ids'.split())
tr.to_csv('peers71.csv',index=False)
print(tr.groupby('policy').agg({'peers':'mean','later_parent':lambda z:(z>0).sum(),'other_event_not_before_parent':lambda z:(z>0).sum()} ).to_string())
assert len(tr)==1440 and tr[tr.policy=='earlier'].other_event_not_before_parent.sum()==0
for name,(j,f) in scores.items():
 assert np.array_equal(f,d[name+'_batch'])
 assert np.array_equal(d[name+'_single'],win(np.sign(w.cb-w.cc)+np.sign(j-50)))
 d[name+'_tie']=win(j-50).where(tie,d.history)
d.to_csv('decisions71.csv',float_format='%.12g')
# Equal repository weighting with fixed numbers from each cohort.
rng=np.random.default_rng(42)
keys=d[['cohort','repo']].drop_duplicates().sort_values(['cohort','repo']).repo
assert d.groupby('cohort').repo.nunique().tolist()==[8,16]
ix=np.c_[rng.integers(8,size=(50000,8)),8+rng.integers(16,size=(50000,16))]
rows=[]
def contrast(name,rule,ref):
 k=name+'_'+rule if name!='Git' else rule
 x=d[k];base=d[ref]
 means=(x-base).groupby(d.repo).mean().loc[keys].values
 lo,hi=np.quantile(means[ix].mean(1),[.025,.975])
 rows.append([name,rule,ref,*x.groupby(d.cohort).mean(),x.mean(),(x!=base).sum(),(x-base).mean(),lo,hi])
for name in scores:
 for policy in policies+['tie']:
  contrast(name,policy,'history')
  if policy!='batch':contrast(name,policy,name+'_batch')
 contrast(name,'tie','visible_tie')
for policy in ['visible','visible_tie']:contrast('Git',policy,'history')
u=pd.DataFrame(rows,columns='name policy reference H1 H2 pooled changed delta low high'.split())
u.to_csv('contrasts71.csv',index=False,float_format='%.12g')
print(u[(u.reference=='history')|u.reference.eq('visible_tie')].round(5).to_string(index=False))
print(u[u.policy.eq('recorded')].to_string(index=False))

assert np.array_equal(tr.groupby('policy').other_event_not_before_parent.apply(lambda z:(z>0).sum()).loc[policies],[216,26,6,8,0,0])
assert (d.Astra_recorded!=d.Astra_batch).sum()==21 and (d.Opus_recorded!=d.Opus_batch).sum()==14
assert d.Astra_recorded.sum()==165 and d.Opus_recorded.sum()==164
lines=[r'\begin{table*}[tp]\centering\footnotesize',
 r'\caption{What information enters each decision? Each row replays 240 pairs. Changed counts differences in pair credit from the full batch for that judge, including moves to or from a tie. The final column compares each rule with 12-month history alone (0.6438), in percentage points.}\label{t:time71}',
 r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}\toprule',
 r'Scorer & Reference set or policy & Exposed & Changed & H1 & H2 & Pooled & Difference [95\% CI]\\\midrule']
labels=dict(batch='Full repository batch',recorded='Recorded date',event='Event time',parent='Parent time',earlier='Strictly earlier events',single='Two files only',tie='Break ties only',visible='All visible commits',visible_tie='Visible commits on ties')
for name in [*scores,'Git']:
 if name!='Flash':lines.append(r'\midrule')
 for k,r in enumerate(u[(u.name==name)&(u.reference=='history')].itertuples()):
  exp=int((tr[tr.policy==r.policy].other_event_not_before_parent>0).sum())
  ch=str(int((d[name+'_'+r.policy]!=d[name+'_batch']).sum())) if name!='Git' else '--'
  lines.append(' & '.join([name if k==0 else '',labels[r.policy],str(exp),ch,*[f'{z:.4f}' for z in (r.H1,r.H2,r.pooled)],f'{100*r.delta:+.2f} [{100*r.low:+.2f}, {100*r.high:+.2f}]'])+r'\\')
lines.extend([r'\bottomrule\end{tabular*}\par\smallskip',
r'\begin{minipage}{.98\textwidth}\footnotesize Exposed counts queries whose reference set includes another pair with an event timestamp at or after the query parent. All ranks use both files of each included pair. The last two Git rules use only the local path history. Unadjusted percentile intervals use 50,000 common repository draws within cohorts, with eight and sixteen repositories respectively. The pool of candidate pairs was selected retrospectively.\end{minipage}\end{table*}'])
Path('../generated/time71.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
