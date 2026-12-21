from pathlib import Path
import pandas as pd,numpy as np,scipy.stats as st, json,re
from collections import Counter
r=Path('inputs/r')
a=r/'01_sealed_legacy_and_core'
b=r/'03_p5_remediation/step2_holdout2'
s=Path('src/v17_3_en')
out=Path('inputs/p04')
read=lambda p:pd.read_csv(p,float_precision='round_trip')
f=read(a/'reconstruct_p0/p0a_signflip_slots.csv')
pm=json.loads((out/'p0_4_rerun_manifest_sha256.json').read_text())['corrected_parent_mapping']
same=(f.source_family+'/'+f.source_project).map(pm)==(f.target_family+'/'+f.target_project).map(pm)
assert same.sum()==30 and len(f)==14610
print('removed',f[same].groupby(['source_project','target_project']).sign_flip.sum())
for x in [f,f[~same]]:
 print(len(x),x.sign_flip.sum(),x.sign_flip.mean(),x.sign_flip.isna().sum())
t=read(a/'results_v15/stage1_matched_pairs_detail.csv')
print('direction',np.sign(t.loc_pos-t.loc_neg).value_counts(),np.sign(t.loc_pos-t.loc_neg).groupby([t.family,t.project]).sum().value_counts())
ext=read(Path('inputs/ext.csv'))
core=read(a/'reconstruct_p0/p0a_project_method_metrics.csv')
z=pd.concat([core,ext],ignore_index=True)
z['target']=z.family+'/'+z.project
z['parent']=z.target.map(pm)
assert not z.parent.isna().any()
z=z.set_index(['model','target'])
for row in read(out/'affected_4targets_before_after.csv').itertuples():
 z.loc[(row.method,row.target),'auc_paired']=row.after_paired
v=z.reset_index().groupby(['parent','model']).auc_paired.mean().unstack()
assert v.shape==(39,28) and np.allclose(v.mean().sort_index(),read(out/'legacy_28methods_39parents_2916edges.csv').set_index('method').mean_39.sort_index())
def adj(p):
 p=np.array(p)
 o=np.argsort(p)
 return np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))[o.argsort()]
def ci(x):
 return np.quantile(np.random.default_rng(42).choice(np.array(x),size=(50000,len(x))).mean(1),[.025,.975])
l=[]
for m in ext.model.unique():
 d=(v[m]-v.HDP_Random_LR).round(12)
 l.append([m,d.mean(),*ci(d),st.wilcoxon(d,method='approx').pvalue])
q=pd.DataFrame(l,columns=['model','delta39','lo','hi','p_asym'])
q['holm']=adj(q.p_asym)
print(q.sort_values('delta39').to_string(index=False))
q.to_csv('parent_sensitivity.csv',index=False)
def pval(x):
 return st.wilcoxon(x,zero_method='wilcox',method='approx').pvalue
def flip(x):
 c=Counter({0:1})
 for h in x:
  d=Counter()
  for k,j in c.items():
   d[k+h]+=j;d[k-h]+=j
  c=d
 return sum(j for k,j in c.items() if abs(k)>=abs(sum(x)))/2**len(x)
for proto in ['primary_5seed_gelu','sensitivity_1seed_relu']:
 w=pd.concat([read(s/f'data/{proto}_holdout{i}_pairs.csv') for i in [8,2]],ignore_index=True)
 for p in (r/'06_phase4_modern_lora_outputs/per_model').glob('pair_scores_pooled24*.csv'):
  sub=read(p).set_index('pair_id')
  w[p.stem[21:]]=w.pair_id.map(sub.win)
 cols=['hist','judge','fusion','linear_base','linear_rp','mlp_base','mlp_rp']+list(w.columns[-4:])
 print(proto)
 for sl,df in [('all',w),('sh',w[w.buggy_is_shorter]),('test2',w.iloc[80:]),('test2_short',w.iloc[80:].query('buggy_is_shorter'))]:
  g=(df.groupby('repo')[cols].sum()*2).astype(int)
  for k in (cols+['fusion-judge','hist-linear_base','hist-fusion','hist-judge','mlp_rp-mlp_base'] if sl=='all' and proto.startswith('primary') else ['fusion','mlp_rp-mlp_base']):
   if '-' in k:
    i,j=k.split('-');d=g[i]-g[j]
   else:d=g[k]-(5 if sl in ['sh','test2_short'] else 10)
   print(sl,k,round(df[k].mean(),5) if k in df else '-',round(pval(d),7),round(flip(d),7))
 if proto.startswith('primary'):
  for k in ['hist','linear_base','judge','fusion']:
   print(k,'active',w[w.cc>0][k].mean(),'both',w[(w.cc>0)&(w.cb>0)][k].mean())
  for m in cols[-4:]:
   print(m,[(k,round(pval(((w[m]-w[k])*2).groupby(w.repo).sum()),6)) for k in ['hist','linear_base','judge']])
  print('pooled tie',w[w.cb==w.cc].judge.value_counts())

import scipy
print('scipy',scipy.__version__)
w=pd.concat([read(s/f'data/primary_5seed_gelu_holdout{i}_pairs.csv') for i in [8,2]],ignore_index=True).set_index('pair_id')
print('float vs integer')
for col in cols[:7]:
 avg=w.groupby('repo')[col].mean()
 print(col,st.wilcoxon(avg-.5).pvalue,st.wilcoxon(np.rint(avg*20)-10).pvalue)
res=[]
for p in sorted(Path('inputs/phase2').glob('*holdout1*.csv')):
 h=pd.concat([read(p),read(str(p).replace('holdout1','holdout2'))]).set_index('pair_id').loc[w.index]
 assert h.repo.equals(w.repo)
 for col in ['primary_linear_base','primary_linear_rp','primary_mlp_base','primary_mlp_rp']:
  scores=h[col]
  d=((scores-.5)*2).groupby(w.repo).sum()
  delta=((scores-w['hist'])*2).groupby(w.repo).sum()
  res.append([p.stem[21:],col,scores.iloc[80:].mean(),scores.mean(),pval(d),pval(delta),flip(d),pval(d.loc[w.repo.iloc[80:].unique()])])
df=pd.DataFrame(res,columns=['model','head','h2','p24','vs50','vsHist','flip50','pH2'])
for col in ['vs50','vsHist']:
 df[col+'BH']=st.false_discovery_control(df[col])
 df[col+'Holm']=adj(df[col])
print(df.round(5).to_string(index=False))
df.to_csv('frozen_sensitivity.csv',index=False)
for p in Path('inputs/phase3').glob('*pooled24*.csv'):
 h=read(p).set_index('pair_id').loc[w.index]
 assert h.repo.equals(w.repo)
 for k in ['win','fusion_win']:
  for base in ['judge','fusion','hist',None]:
   d=((h[k]-(w[base] if base else .5))*2).groupby(w.repo).sum()
   print(p.stem[21:],k,base,d.mean()/20,pval(d),flip(d))
 x=w['hist'].where(w.cb!=w.cc,h.win)
 d=((x-w['hist'])*2).groupby(w.repo).sum()
 print('tiebreaker',x.mean(),d.mean()/20,ci(d/20),pval(d),flip(d))
print('H2 activity')
u=w.iloc[80:]
print(u.groupby(u.cc==0)[['hist','linear_base','judge','fusion']].mean())
print('frozen pairs relative length',((t.loc_pos-t.loc_neg).abs()/np.maximum(t.loc_pos,t.loc_neg)).describe())

print('Exploratory routing, pair-weighted, same 240 pairs')
routes={}
for k in ['linear_base','linear_rp','mlp_base','mlp_rp','judge']:
 routes[k]=w['hist'].where(w.cb!=w.cc,w[k])
for p in Path('inputs/phase3').glob('*pooled24*.csv'):
 h=read(p).set_index('pair_id').loc[w.index]
 routes[p.stem[21:]]=w['hist'].where(w.cb!=w.cc,h.win)
 print(p.stem, 'incomplete tie cases',sum((w.cb==w.cc)&(h.complete==0)))
rt=[]
for k,x in routes.items():
 for base,y in [('history',w['hist']),('astra_route',routes['astra'])]:
  if k=='astra' and base=='astra_route':continue
  d=((x-y)*2).groupby(w.repo).sum().astype(int)
  rt.append([k,base,x.mean(),x.iloc[:80].mean(),x.iloc[80:].mean(),d.mean()/20,*ci(d/20),pval(d),flip(d),sum(d>0),sum(d==0),sum(d<0)])
rt=pd.DataFrame(rt,columns=['route','vs','p24','H1','H2','delta','lo','hi','p_asym','p_flip','pos','tie','neg'])
rt['within_comparator_Holm_flip']=rt.groupby('vs').p_flip.transform(adj)
rt.to_csv('routing_sensitivity.csv',index=False)
print(rt.round(6).to_string(index=False))
print(df[['vsHist','vsHistBH','vsHistHolm']].lt(.05).sum())
print('S1 repository audit')
print('S1',w.groupby('repo')[['hist','judge','fusion','linear_base','mlp_base','mlp_rp']].mean().to_string())

h=read('inputs/phase3/pair_scores_pooled24_astra.csv').set_index('pair_id').loc[w.index]
mask=(w.cb==w.cc)&(h.complete==0)
print(h[mask][['win','ab_score','ba_score']])
for t0 in [0,0.5,1]:
 x=routes['astra'].mask(mask,t0)
 d=((x-w['hist'])*2).groupby(w.repo).sum().astype(int)
 print('tie stress',t0,x.mean(),d.mean()/20,ci(d/20),flip(d))
print('conditional signed rank, nonzero only')
def signed(x):
 x=np.array(x);x=x[x!=0]
 return flip(np.rint(st.rankdata(abs(x))*2*np.sign(x)).astype(int))
q['p_signrank_exact']=[signed((v[m]-v.HDP_Random_LR).round(12)) for m in q.model]
q['holm_exact']=adj(q.p_signrank_exact)
q['BH_asym']=st.false_discovery_control(q.p_asym)
q.to_csv('parent_sensitivity.csv',index=False)
print(q.sort_values('p_asym').round(6).to_string(index=False))
print('mde implied SE from percentiles bootstrap')
for x in [w.linear_base-w['hist'],routes['astra']-w['hist'],h.fusion_win-w['hist']]:
 a1=x.groupby(w.repo).mean().to_numpy()
 zsum=st.norm.ppf(.975)+st.norm.ppf(.8)
 print(zsum*a1.std()/np.sqrt(24),np.ceil((zsum*a1.std(ddof=1)/.05)**2))

# Marginal size AUC in retained modules via all cross-pairs within a release
u=core.query("model=='ManualDown_Size'").copy()
u['parent']=(u.family+'/'+u.project).map(pm)
rows=[]
for (fam,prj),g in t.groupby(['family','project']):
 assert g.pos_row_idx.nunique()==len(g)==g.neg_row_idx.nunique() and not set(g.pos_row_idx)&set(g.neg_row_idx)
 A=g.loc_pos.to_numpy();B=g.loc_neg.to_numpy()
 rows.append([fam,prj,len(g),st.mannwhitneyu(A,B).statistic/(len(g)**2),.5+.5*np.sign(A-B).mean()])
u=u.merge(pd.DataFrame(rows,columns=['family','project','n','retained_allpairs','paired']))
print('ManualDown 75 and 39',u[['auc_full','retained_allpairs','paired']].mean(),u.groupby('parent')[['auc_full','retained_allpairs','paired']].mean().mean())
u.to_csv('size_composition.csv',index=False)
for m in ['HDP_Random_LR','TargetOnly_MeanRank']:
 e=core.query('model==@m').copy()
 e['parent']=(e.family+'/'+e.project).map(pm)
 print('core',m,e.auc_full.mean(),e.groupby('parent').auc_full.mean().mean())
print('S7')
p3=[0.2278,0.4997,0.7689,0.9548]
print('BH',st.false_discovery_control(p3),'Holm',adj(p3))
print('Full eval precision comparison',[(k, np.mean(w[k])*240) for k in ['hist','fusion','linear_base']])

# Feasible fused scores, vary only failed directions, rerank all files of each affected repo
from itertools import product
bounds=[]
for name,g in h.groupby('repo'):
 n=len(g)
 hr=st.rankdata(np.r_[g.cb,g.cc])*2
 bad=np.where(g.complete.to_numpy()==0)[0]
 net=g.pair_score.to_numpy()
 assert np.all((g.ab_ok+g.ba_ok)>=1)
 def wins(net):
  z=2*st.rankdata(np.concatenate([net,100-net],axis=-1),axis=-1)+hr
  return .5+.5*np.sign(z[...,:n]-z[...,n:])
 assert np.all(wins(net)==g.fusion_win)
 if len(bad):
  choices=np.array(list(product(range(101),repeat=len(bad))))
  arr=np.tile(net,(len(choices),1))
  for j,k in enumerate(bad):
   row=g.iloc[k]
   arr[:,k]=((row.ab_score if row.ab_ok else choices[:,j])+100-(row.ba_score if row.ba_ok else choices[:,j]))/2
  value=wins(arr).sum(axis=1)
 else:value=np.array([g.fusion_win.sum()])
 bounds.append([name,len(bad),value.min(),value.max()])
bd=pd.DataFrame(bounds,columns=['repo','missing','min_wins','max_wins'])
print('bounds',bd.iloc[:,1:].sum())
bd.to_csv('bounds.csv',index=False)
print('legacy 40',read(a/'reconstruct_p0/p0a_unique_repo_method_table.csv').query('model=="ManualDown_Size"').auc_full_mean_n40)
print('logits',[(p.name, read(p).groupby('buggy_is_shorter').win.mean().to_dict()) for p in (s/'data').glob('modern21*.csv')])
print('counts correct',float((t.loc_pos==t.loc_neg).mean()))

orig=read(b/'eval/holdout2_all_pair_scores.csv').set_index('pair_id')
final=w.loc[orig.index]
sens=read(s/'data/sensitivity_1seed_relu_holdout2_pairs.csv').set_index('pair_id').loc[orig.index]
for label,g in [('step2b_fixed',orig),('primary',final),('sensitivity',sens)]:
 x=g[g.buggy_is_shorter]
 d=((x.mlp_rp-x.mlp_base)*2).groupby(x.repo).sum()
 c=((g.fusion-.5)*2).groupby(g.repo).sum()
 print(label, g['hist'].mean(),g.fusion.mean(),flip(c.astype(int)),x.mlp_base.mean(),x.mlp_rp.mean(),d.mean()/10,flip(d.astype(int)),pval(d))
print('Step2b_fixed vs final differences',(orig[['hist','fusion','mlp_base','mlp_rp']]!=final[['hist','fusion','mlp_base','mlp_rp']]).sum())
print('Step2b_fixed vs sensitivity differences',(orig[['mlp_base','mlp_rp']]!=sens[['mlp_base','mlp_rp']]).sum())
