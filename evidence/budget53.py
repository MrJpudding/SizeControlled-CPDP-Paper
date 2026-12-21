"""Offline analysis. Run with Python 3.11, numpy and pandas from evidence/."""
import math,statistics
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
def read(name):return pd.read_csv(root/(name+'.csv'),float_precision='round_trip')
def save(name,rows):pd.DataFrame(rows).to_csv(root/('budget53_'+name+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
files=read('budget53_files')
assert len(files)==880 and (files.shared_chars<=4096).all() and (files.shared_chars<=files.orig_chars).all()
assert files[['shared_tokens_jina','shared_tokens_qwen']].apply(lambda s:s.between(1,1024)).all().all()
coverage=[]
for cohort,g in list(files.groupby('cohort'))+[('Pooled',files[files.cohort.isin(['H1','H2'])])]:
 coverage.append(dict(cohort=cohort,n_files=len(g),complete=(g.shared_chars==g.orig_chars).sum(),median_fraction=(g.shared_chars/g.orig_chars).median(),median_chars=g.shared_chars.median(),jina_tokens=g.shared_tokens_jina.median(),qwen_tokens=g.shared_tokens_qwen.median()))
save('coverage',coverage)
new=read('budget53_pairs')
old=read('ablation51_pairs')
J,Q='jina_code_v2','qwen25_coder_1_5b'
models=[J,Q];heads=['linear','mlp'];conditions=['base','rp']
assert len(new)==960 and not new.duplicated(['pair_id','model','head']).any()
cells=[];tests=[]
for scope,K in [('H1',8),('H2',16),('Pooled',24)]:
 frame=new if K==24 else new[new.cohort==scope]
 ref=frame.drop_duplicates('pair_id').set_index('pair_id').sort_index()
 assert len(ref)==K*10 and ref.repo.nunique()==K and (ref.groupby('repo').size()==10).all()
 repos=pd.get_dummies(ref.repo,dtype=float).values
 draws=np.random.default_rng(42).integers(0,K,size=(50000,K))
 def interval(w):
  x=w@repos/repos.sum(axis=0)
  return (x.mean(),*np.quantile(x[draws].mean(axis=1),[.025,.975]))
 log=np.log(np.r_[ref.sloc_buggy,ref.sloc_clean])
 short=ref.buggy_is_shorter.astype(bool).values
 results={}
 for label,source in [('native',old),('shared',new)]:
  for model in models:
   for head in heads:
    t=source[(source.model==model)&(source['head']==head)].set_index('pair_id').loc[ref.index]
    for col in ['sloc_buggy','sloc_clean','repo','cohort','buggy_is_shorter']: assert np.array_equal(ref[col],t[col])
    for cond in conditions:
     x=t[cond+'_sb'].values;y=t[cond+'_sc'].values
     assert np.isfinite(np.r_[x,y]).all()
     w=(1+np.sign(x-y))/2
     assert np.array_equal(w,t[cond+'_win'])
     r=statistics.correlation(log.tolist(),np.r_[x,y].tolist())
     assert abs(r-np.corrcoef(log,np.r_[x,y])[0,1])<1e-13
     est,lo,hi=interval(w)
     results[label,model,head,cond]=(w,r)
     cells.append(dict(scope=scope,budget=label,model=model,head=head,condition=cond,n=len(w),k=K,accuracy=est,lo=lo,hi=hi,short=w[short].mean(),long=w[~short].mean(),ties=(x==y).sum(),ties_tol=(abs(x-y)<=1e-12).sum(),r=r,r2=r*r))
 def diff(kind,m,h,c,a,b):
  x,r=results[a];y,s=results[b]
  est,lo,hi=interval(100*(x-y))
  tests.append(dict(scope=scope,comparison=kind,model=m,head=h,condition=c,k=K,n=len(x),delta_pp=est,lo_pp=lo,hi_pp=hi,gains=((x==1)&(y==0)).sum(),losses=((x==0)&(y==1)).sum(),tie_changes=((x!=y)&((x==.5)|(y==.5))).sum(),changes=(x!=y).sum(),delta_r=r-s,delta_r2=r*r-s*s))
 for h in heads:
  for m in models:
   for c in conditions:diff('shared-native',m,h,c,('shared',m,h,c),('native',m,h,c))
   diff('RP-Base',m,h,'both',('shared',m,h,'rp'),('shared',m,h,'base'))
  for c in conditions:diff('Jina-Qwen','both',h,c,('shared',J,h,c),('shared',Q,h,c))
save('cells',cells);save('contrasts',tests)

table=[r'\begin{table*}[!t]\centering\footnotesize',
r'\caption{The same source prefix for both encoders. Each row compares the original input limit with the common prefix on 240 pairs. The paired difference is common minus original in percentage points. Gains and losses count changes in pair decisions. Correlations use scores and full-file log SLOC across 480 files.}\label{t:commonprefix}',
r'\setlength{\tabcolsep}{6pt}\begin{tabular}{@{}lllrrcrrrr@{}}\toprule',
r'Encoder & Head & Setting & Original & Common & Difference [95\% CI] & Gains & Losses & $r_{\rm orig}$ & $r_{\rm common}$\\\midrule']
for m in models:
 if m==Q:table.append(r'\midrule')
 for h in heads:
  for c in conditions:
   def find(rows):
    return next(t for t in rows if (t['scope'],t['model'],t['head'],t['condition'])==('Pooled',m,h,c))
   a=find([t for t in cells if t['budget']=='native'])
   b=find([t for t in cells if t['budget']=='shared'])
   t=find([t for t in tests if t['comparison']=='shared-native'])
   assert t['tie_changes']==0
   row=['Jina' if m==J else 'Qwen 1.5B','Linear' if h=='linear' else 'MLP','Base' if c=='base' else 'R+P',f"{a['accuracy']:.4f}",f"{b['accuracy']:.4f}",r"$%+.2f\ [ %+.2f, %+.2f ]$"%(t['delta_pp'],t['lo_pp'],t['hi_pp']),str(t['gains']),str(t['losses']),'$%+.3f$'%a['r'],'$%+.3f$'%b['r']]
   table.append(' & '.join(row)+r'\\')
table += [r'\bottomrule\end{tabular}',r'\end{table*}']
(root.parent/'generated/budget53.tex').write_text('\n'.join(table)+'\n',encoding='utf8')

