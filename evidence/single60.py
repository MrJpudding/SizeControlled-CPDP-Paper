"""From evidence/, evaluate a uniform single-source draw exactly."""
import numpy as np,pandas as pd
from pathlib import Path
def read(f):return pd.read_csv(f+'.csv',keep_default_na=False)
p=read('eligibility').set_index('target').parent.to_dict()
construct={r.target:set(r.constructs.split('|'))-{''} for r in read('direct60').itertuples()}
cache=read('expanded_cells').set_index(['target','method'])
ks=read('ks42_edges').set_index(['target','source'])
flags=set(map(tuple,read('flags60')[['source','target','method']].values))
four=read('source38_releases').set_index(['target','method'])
other=read('replay60').set_index(['target','method'])
old=np.load('source_ranks38.npz')
v=np.load('source_delta.npz')
new=np.load('delta60.npz')
mod=np.load('modules.npz')
edges=[];rows=[]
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
 b='HDP_Random_LR'
 mats[b]=new[t+'/'+b]
 assert len(mats)==24
 for b,d in mats.items():
  ref=cache.loc[(t,b)]
  assert d.shape==(len(src),ref.pairs) and d.dtype.kind=='i'
  wins=(d>0).sum(1);ties=(d==0).sum(1)
  acc=(wins+ties*.5)/d.shape[1]
  single=acc.mean()
  balanced=pd.Series(acc,index=[p[s] for s in src]).groupby(level=0).mean().mean()
  ensemble=.5+.5*np.sign(d.sum(0,dtype=np.int64)).mean()
  if b in old['__methods__']:
   q=four.loc[(t,b)]
   assert abs(q.ctrlB_C-single)<1e-12
   floating=q.base_C
   count=q.n_fallbacks
  else:
   q=other.loc[(t,b)]
   assert abs(q.single-single)<1e-12
   floating=q.float_ensemble
   count=q['flags']
  reported=internal=0
  for j,s in enumerate(src):
   f=int((s,t,b) in flags)
   if b=='HDP_KS_Nam':
    u=ks.loc[(t,s)]
    assert abs(acc[j]-u.refit_auc_paired)<1e-10
    f=int(u.ks_fallback_hist)
   change=int(b=='HDP_Construct' and len(construct[t]&construct[s])<2)
   reported+=f;internal+=change
   edges.append([t,b,s,ref.pairs,wins[j],ties[j],acc[j],f,change])
  assert reported==count,(t,b,reported,count)
  rows.append([t,p[t],b,len(src),single,balanced,ensemble,single-ensemble,reported,internal,int(sum(ties==ref.pairs)),floating,ref.C,ref.archive])
r=pd.DataFrame(rows,columns='target parent method sources single balanced ensemble gap reported substitutions all_tie floating cached archive'.split())
assert len(r)==1800 and len(edges)==69984 and len(flags)+1937==r.reported.sum()
for name,field in [('source_release','exact'),('expanded_refits','single')]:
 a=read(name)
 z=a.merge(r,on=['target','method'],validate='1:1',suffixes=('_old',''))
 assert len(z)==len(a)
 assert (abs(z.exact-z.ensemble) if field=='exact' else abs(z.single_old-z.single)).max()<1e-12
pd.DataFrame(edges,columns='target method source pairs wins ties accuracy reported construct_switch'.split()).to_csv('edge60.csv',index=False)
r.to_csv('targets60.csv',index=False)
m=r.groupby(['parent','method'])[['single','balanced','ensemble','gap']].mean()
q=m.groupby('method').mean()
g=m.gap.unstack()
assert g.shape==(39,24) and g.notna().all().all()
ix=np.random.default_rng(42).integers(39,size=(50000,39))
w=np.stack([np.bincount(i,minlength=39) for i in ix])
q['lo'],q['hi']=np.percentile(w@g.to_numpy()/39,[2.5,97.5],axis=0)
radius=np.percentile(abs(w@g.to_numpy()/39-g.mean().to_numpy()).max(axis=1),95)
q['joint_lo']=q.gap-radius
q['joint_hi']=q.gap+radius
print('radius',radius)
q=q.join(r.groupby('method')[['sources','reported','substitutions','all_tie']].sum())
for field in ['cached','floating','archive']:
 z=r.assign(diff=r.ensemble-r[field])
 q['different_'+field]=z.assign(changed=z['diff'].abs()>1e-10).groupby('method').changed.sum()
 q['shift_'+field]=z.groupby(['method','parent'])['diff'].mean().groupby('method').mean()
q.to_csv('summary60.csv')
print(q.round(5).to_string())

