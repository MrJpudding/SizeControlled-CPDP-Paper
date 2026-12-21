from pathlib import Path
"""Compare sibling rules on precisely the same sources per target, including an equal-parent vote."""
import pandas as pd,numpy as np
def read(f):return pd.read_csv(f+'.csv',float_precision='round_trip')
p=read('eligibility').set_index('target').parent.to_dict()
meta=read('dictionary66').set_index('method')
roles=meta[meta.unit=='edge'].role
core=roles[roles!='proxy'].index
assert len(core)==22 and len(roles)==24
e=read('edge60')
assert len(e)==69984 and not e.duplicated(['source','target','method']).any()
e['class']=np.select([(e.reported==1)&(e.ties==e.pairs),e.reported==1,e.ties==e.pairs],['flag_all_ties','flag_other','unflagged_all_ties'],default='unflagged_other')
status=pd.crosstab(e.method,e['class'])
status['role']=roles
status['missing']=2916-status.sum(axis=1,numeric_only=True)
assert (status.missing==0).all()
status.to_csv('returns74.csv')
old=np.load('source_ranks38.npz')
v=np.load('source_delta.npz')
new=np.load('delta60.npz')
mod=np.load('modules.npz')
rows=[];ledger=[]
baseline=read('targets60').set_index(['target','method'])
for t in sorted(p):
 src=old[t+'/sources'].tolist()
 assert len(set(src))==len(src) and set(src)=={s for s in p if p[s]!=p[t] and s.split('/')[0]!=t.split('/')[0]}
 n=mod[t+'/y'].size
 a=old[t+'/ranks']
 dif=(a[:,:,0]-a[:,:,1])*2*n
 assert abs(dif-dif.round()).max()<1e-6
 mats=dict(zip(old['__methods__'],dif.round().astype(np.int64)))
 if t in v:mats.update(zip(v['methods'],v[t]))
 else:mats.update({k:new[t+'/'+k] for k in v['methods']})
 mats['HDP_Random_LR']=new[t+'/HDP_Random_LR']
 assert set(mats)==set(roles.index)
 sub=e[e.target==t]
 eligible=sub.pivot(index='source',columns='method',values='class').loc[src,core]
 assert eligible.notna().all().all()
 ok=(eligible=='unflagged_other').all(axis=1).values
 unflag=~eligible.isin(['flag_all_ties','flag_other']).any(axis=1).values
 for i,s in enumerate(src):ledger.append([t,s,p[t],p[s],int(unflag[i]),int(ok[i])])
 for name,d in mats.items():
  f=sub[sub.method==name].set_index('source').loc[src]
  assert np.array_equal((d==0).sum(1),f.ties) and np.array_equal((d>0).sum(1),f.wins)
  for tag,mask in [('all',np.ones(len(src),bool)),('no_flags',unflag),('common',ok)]:
   if not mask.any():continue
   parents=np.array([p[s] for s in src])[mask]
   u,inv,counts=np.unique(parents,return_inverse=True,return_counts=True)
   weights=np.lcm.reduce(counts)//counts[inv]
   assert weights.sum()*2*n<2**53
   z=d[mask].astype(np.int64)
   def score(r):return (1+np.sign(r).mean())/2
   val=score(z.sum(0))
   if tag=='all':assert abs(val-baseline.loc[(t,name),'ensemble'])<1e-12
   rows.append([t,p[t],name,roles[name],tag,mask.sum(),len(u),val,score(weights@z)])
edges=pd.DataFrame(ledger,columns='target source target_parent source_parent no_flags common'.split())
edges.to_csv('mask74.csv',index=False)
cells=pd.DataFrame(rows,columns='target parent method role panel edges source_parents release_vote parent_vote'.split())
cells.to_csv('cells74.csv',index=False,float_format='%.14g')
out=[]
for tag,foo in cells.groupby('panel'):
 targets=set(foo.target)
 g=cells[(cells.panel=='all')&cells.target.isin(targets)]
 print(tag,len(targets),foo.parent.nunique(),set(p)-targets,foo.edges.sum()/24)
 a=foo.groupby(['parent','method']).release_vote.mean().unstack()
 b=foo.groupby(['parent','method']).parent_vote.mean().unstack()
 q=g.groupby(['parent','method']).release_vote.mean().unstack()
 idx=np.random.default_rng(42).integers(len(a),size=(50000,len(a)))
 for k in roles.index:
  for policy,diff in [('source_parent',b[k]-a[k]),('source_mask',a[k]-q[k]),('vs_random',a[k]-a.HDP_Random_LR)]:
   low,high=np.quantile(diff.to_numpy()[idx].mean(1),[.025,.975])
   out.append([tag,k,roles[k],policy,len(targets),len(a),int(foo[foo.method==k].edges.sum()),a[k].mean(),b[k].mean(),q[k].mean(),diff.mean(),low,high])
r=pd.DataFrame(out,columns='panel method role policy targets parents edges dataset parent all_dataset delta low high'.split())
r.to_csv('contrasts74.csv',index=False,float_format='%.14g')
for tag,pol in [('all','source_parent'),('common','source_mask'),('common','vs_random')]:
 a=r[(r.panel==tag)&(r.policy==pol)&(r.role!='proxy')].sort_values('delta')
 print(tag,pol,'outside',sum((a.high<0)|(a.low>0)),a.delta.median())
 print(a.iloc[[0,-1]][['method','dataset','parent','all_dataset','delta','low','high']].round(6).to_string(index=False))
print(status.groupby('role').sum().to_string())

assert edges.common.sum()==938 and edges.no_flags.sum()==979
assert set(p)-set(edges.target[edges.common==1])=={'NASA/PC5'}
def fmt(z):return f'{100*z.delta:+.2f} [{100*z.low:+.2f}, {100*z.high:+.2f}]'
lines=[r'\begin{table*}[tp]\centering\footnotesize',
r'\caption{Two source sensitivities. Left, all 75 targets with 2,916 edges. Right, the same 74 targets in each column of the comparison after excluding PC5. The restricted library contains 938 shared edges. Differences are in percentage points with marginal 95\% intervals.}\label{t:common74}',
r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule',
r'&\multicolumn{3}{c}{Weight per source parent instead of per dataset}&\multicolumn{3}{c}{Shared sources instead of all eligible sources}\\',
r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
r'Rule & Dataset & Parent & Difference & All & Shared & Difference\\\midrule']
for role,desc in [('control','Transfer controls'),('variant','Local transfer variants'),('proxy','Proxies evaluated separately on the same source sets')]:
 lines.append(r'\multicolumn{7}{l}{\textit{'+desc+r'}}\\')
 for k in roles[roles==role].index:
  q=r[r.method==k]
  x=q[(q.panel=='all')&(q.policy=='source_parent')].iloc[0]
  y=q[(q.panel=='common')&(q.policy=='source_mask')].iloc[0]
  lines.append(' & '.join([meta.at[k,'display'],f'{x.dataset:.4f}',f'{x.parent:.4f}',fmt(x),f'{y.all_dataset:.4f}',f'{y.dataset:.4f}',fmt(y)])+r'\\')
 if role!='proxy':lines.append(r'\midrule')
lines.extend([r'\bottomrule\end{tabular*}\par\smallskip',
r'\begin{minipage}{.97\textwidth}\footnotesize Scores use exact sums of source midrank differences. The restricted library retains an edge only if none of the 22 controls and variants reported a fallback or tied every assigned pair on it. Neither proxy determined eligibility. All sources on the right receive equal dataset weight. Each comparison resamples target parents with the corresponding source sets fixed.\end{minipage}\end{table*}'])
Path('../generated/common74.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
# Differences in parent scores; recompute deleted-parent means directly.
wide=read('expanded_cells').groupby(['parent','method']).archive.mean().unstack()
ans=[]
for r0 in read('forest_data').itertuples():
 gap=(wide[r0.method]-wide[r0.reference])*100
 assert np.isclose(gap.mean(),r0.gap)
 for par0 in wide.index:ans.append([r0.reference,r0.method,par0,gap.at[par0],gap.drop(par0).mean()])
loo=pd.DataFrame(ans,columns='reference method parent parent_gap without_parent'.split())
assert len(loo)==2106
loo.to_csv('deletions74.csv',index=False,float_format='%.13g')
ranges=loo.groupby(['reference','method']).without_parent.agg(['min','max'])
print('zero range',ranges[(ranges['min']<=0)&(ranges['max']>=0)].index.tolist())
