"""Check the two earlier audits without inventing individual votes."""
import pandas as pd,numpy as np,random
d=pd.read_csv('dev_audit79.csv')
assert len(d)==200 and d.pair_id.is_unique
rng=random.Random(42)
s=set(d.index[d.warning])
for lang in ('java','python'):
 g=d[d.language==lang]
 pool={r:list(v.index) for r,v in g.groupby('repo')}
 for v in pool.values():rng.shuffle(v)
 for v in pool.values():
  if s.isdisjoint(v):s.add(v[0])
 while len(s.intersection(g.index))<30:
  m=len(s)
  for v in pool.values():
   if len(s.intersection(g.index))==30:break
   if set(v)-s:s.add(next(i for i in v if i not in s))
  assert len(s)>m
obs=d.human_label_3class.notna()
print('seeded membership mismatch',len(set(d.index[obs])^s))
assert set(d.index[obs])==s
d['sampled']=obs
d['nonfunctional']=d.human_label_3class=='Non_Functional_Style_Warning'
d['uncertain']=d.human_label_3class=='Ambiguous_Refactor'
v=d.groupby(['language','repo','warning']).agg(N=('pair_id','size'),n=('sampled','sum'),edits=('nonfunctional','sum'),uncertain=('uncertain','sum')).reset_index()
assert v.n.min()>0 and v.n.sum()==60
v['pi']=v.n/v.N
v['weighted']=v.edits/v.pi
print(len(v),v.pi.min(),v.weighted.sum()/200,(v.uncertain/v.pi).sum()/200)
v.to_csv('inclusion79.csv',index=False)
w=pd.read_csv('consensus79.csv').dropna()
assert len(w)==32 and len(w.groupby(['repo','buggy_is_shorter']))==32
b=pd.read_csv('src/v17_3_en/data/primary_5seed_gelu_holdout2_pairs.csv')
w=w.merge(b,on=['pair_id','repo','buggy_is_shorter'],validate='1:1').merge(pd.read_csv('decisions71.csv')[['pair_id','history','Flash','Flash_batch','Astra','Opus']],on='pair_id',validate='1:1')
c=pd.read_csv('src/v17_3_en/data/sensitivity_1seed_relu_holdout2_pairs.csv')
w=w.merge(c[['pair_id','mlp_base','mlp_rp']].rename(columns={'mlp_base':'old_base','mlp_rp':'old_rp'}),on='pair_id',validate='1:1')
assert len(w)==32
for key in ['Flash','Astra','Opus']:
 w[key]=np.sign(w[key]-50)/2+.5
assert w[['Flash','Astra','Opus']].notna().all().all()
f=w.consensus_label=='Functional_Bug'
out=pd.DataFrame([z[['history','Flash','Flash_batch','linear_base','linear_rp','mlp_base','mlp_rp','old_base','old_rp','Astra','Opus']].mean() for z in [w,w[w.consensus_label!='Non_Functional_Edit'],w[f],w[f&w.buggy_is_shorter],w[f&~w.buggy_is_shorter]]],index=['all32','retained27','functional24','short14','long10']).T
print(out.round(4))
out.to_csv('slices79.csv',index_label='rule')


