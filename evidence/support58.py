"""Run in evidence/. Restrict the scored cohort after constructing archived batch ranks."""
import pandas as pd,numpy as np
d=pd.read_csv('src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv').set_index('pair_id')
assert d.index.is_unique and len(d)==160
for k in ['astra','claude']:
 x=pd.read_csv('inputs/phase3/pair_scores_pooled24_'+k+'.csv').set_index('pair_id').loc[d.index]
 for c in ['repo','sloc_buggy','sloc_clean','cb','cc']:assert (x[c]==d[c]).all()
 d[k]=x.win;d[k+'_fusion']=x.fusion_win
lo=d[['sloc_buggy','sloc_clean']].min(axis=1);hi=d[['sloc_buggy','sloc_clean']].max(axis=1)
g=d[(lo>=40)&(hi<=600)&(10*hi<=11*lo)&(hi>lo)]
assert len(g)==112 and g.buggy_is_shorter.sum()==60
cols='hist linear_base linear_rp fusion mlp_base mlp_rp judge astra astra_fusion claude claude_fusion'.split()
r=g.groupby(['repo','buggy_is_shorter'])[cols].mean()
print(len(r),g.repo.nunique())
s=pd.DataFrame(dict(full=d[cols].mean(),restricted=g[cols].mean(),balanced=r.groupby(level=0).mean().mean(),short=g[g.buggy_is_shorter==1][cols].mean()))
print(s.round(4))
s.to_csv('support58.csv',index_label='method')
