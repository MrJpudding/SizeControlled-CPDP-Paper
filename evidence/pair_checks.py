"""Independent checks of the saved external scores. No model or network requests."""
import numpy as np,pandas as pd
from scipy.stats import rankdata
from pathlib import Path
def read(p):
 x=pd.read_csv(p,float_precision='round_trip').set_index('pair_id')
 assert x.index.is_unique
 return x
w=pd.concat([read(f'src/v17_3_en/data/primary_5seed_gelu_holdout{k}_pairs.csv') for k in (8,2)])
assert len(w)==240 and w.index.is_unique and w.repo.nunique()==24
assert (w.groupby('repo').size()==10).all() and (w.groupby('repo').buggy_is_shorter.sum()==5).all()
def wins(a,b):return .5+.5*np.sign(np.array(a)-np.array(b))
def check(a,b):
 assert np.array_equal(a,b),np.where(np.asarray(a)!=np.asarray(b))[0][:20]
check(wins(w.cb,w.cc),w['hist'])
for k in ['linear_base','linear_rp','mlp_base','mlp_rp']:check(wins(w[k+'_sb'],w[k+'_sc']),w[k])
def fusion(scores,archived):
 for ix in w.groupby('repo').indices.values():
  v=w.iloc[ix]
  j=scores.iloc[ix]
  a=2*rankdata(np.r_[v.cb,v.cc])+2*rankdata(np.r_[j,100-j])
  check(wins(a[:10],a[10:]),archived.iloc[ix])
check(wins(w.bidir_score,50),w.judge)
fusion(w.bidir_score,w.fusion)
for key,counts in [('astra',(229,210)),('claude',(240,189))]:
 h=read(f'inputs/phase3/pair_scores_pooled24_{key}.csv').loc[w.index]
 for col in ['repo','sloc_buggy','sloc_clean','cb','cc']:check(w[col],h[col])
 u=h.ab_score.where(h.ab_ok==1,50)
 v=h.ba_score.where(h.ba_ok==1,50)
 s=(100+u-v)/2
 s.iloc[:80]=s.iloc[:80].where(h.complete.iloc[:80]==1,50)
 check(s,h.pair_score)
 check(wins(s,50),h.win)
 fusion(s,h.fusion_win)
 complete=h.loc[h.complete==1]
 assert (len(complete),complete.flip_agreement.sum())==counts
for p in Path('inputs/phase2').glob('pair_scores_holdout*_*.csv'):
 h=read(p)
 check(h.repo,w.loc[h.index].repo)
 for k in ['primary_linear_base','primary_linear_rp','primary_mlp_base','primary_mlp_rp']:
  check(wins(h[k+'_sb'],h[k+'_sc']),h[k])
print('Checked history, code heads, saved judge scores and three fusion rules on the external pairs.')

