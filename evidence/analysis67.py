"""Offline sensitivity checks. Run in evidence after single60 and terms66."""
import numpy as np,pandas as pd
from pathlib import Path
def read(n):return pd.read_csv(n+'.csv',float_precision='round_trip')
def save(n,rows,cols):
 d=pd.DataFrame(rows,columns=cols.split())
 d.to_csv(n+'67.csv',index=False)
 return d
def win(x):return (np.sign(x)+1)/2
def stats(d):
 d=np.asarray(d,dtype=float);assert np.isfinite(d).all()
 ix=np.random.default_rng(42).integers(len(d),size=(50000,len(d)))
 return [d.mean(),*np.quantile(d[ix].mean(1),[.025,.975])]
def by(d,x):return pd.Series(np.asarray(x)).groupby(d.repo.to_numpy()).mean().values
def exact(z):
 x=np.rint(20*z).astype(int);assert np.allclose(x,z*20)
 a=np.array([1],dtype=np.int64)
 for k in abs(x):a=np.pad(a,(0,k))+np.pad(a,(k,0))
 return a[abs(2*np.arange(len(a))-len(a)+1)>=abs(x.sum())].sum()/a.sum()
def holm(p):
 x=np.array(p);ix=np.argsort(x)
 return np.minimum(1,np.maximum.accumulate(x[ix]*np.arange(len(x),0,-1)))[ix.argsort()]
# Empirical case-standardized placement. Controls at the same length only.
M=np.load('modules.npz')
parent=read('eligibility').set_index('target').parent.to_dict()
methods=read('provenance60').method.tolist()
packs=[M,np.load('additional25.npz'),np.load('expanded_scores.npz')]
rows=[]
for t,g in parent.items():
 l=M[t+'/ManualDown_Size'].ravel()
 y=M[t+'/y'].ravel()
 pos=np.where(y==1)[0];neg=np.where(y==0)[0]
 loc,inv=np.unique(l,return_inverse=True)
 pi=np.bincount(inv[pos],minlength=len(loc));ni=np.bincount(inv[neg],minlength=len(loc))
 a=np.intersect1d(inv[pos],inv[neg])
 if not len(a):continue
 v=pi[a]*ni[a]
 # joint length/score order, so ties receive their midrank
 for m in methods:
  key=t+'/'+m
  score=next(z[key].ravel() for z in packs if key in z.files)
  ar=np.rec.fromarrays([inv,score],names='bin,score')
  controls=np.sort(ar[neg])
  order=(np.searchsorted(controls,ar[pos],'left')+np.searchsorted(controls,ar[pos],'right'))*.5
  order-=(ni.cumsum()-ni)[inv[pos]]
  wins=np.bincount(inv[pos],weights=order,minlength=len(loc))[a]
  assert ((wins>=0)&(wins<=v)).all()
  rows.append([t,g,m,len(pos),pi[a].sum(),ni[a].sum(),v.sum(),wins.sum()/v.sum(),(wins/ni[a]).sum()/pi[a].sum()])
r=save('placement',rows,'target parent method positives supported controls edges edge case')
assert len(r)==74*28 and r.parent.nunique()==38
first=r.drop_duplicates('target')
assert (first.supported.sum(),first.controls.sum(),first.edges.sum())==(12698,88551,906833)
p=r.groupby(['parent','method'])[['edge','case']].mean().unstack()
A='HDP_Random_LR';B='TargetOnly_MeanRank'
for key in ['edge','case']:p[key,'gap']=p[key,A]-p[key,B]
rows=[]
for m in methods+['gap']:
 a=p['edge',m];b=p['case',m]
 rows.append([m,*stats(a),*stats(b),*stats(b-a)])
auc=save('adjusted',rows,'method edge el eh case cl ch delta dl dh')
assert np.allclose(auc.set_index('method').loc[[A,B],'edge'],[.530871,.527234],atol=1e-6)
print(auc[auc.method.isin([A,B,'gap'])].round(6).to_string(index=False))
# Literal path windows
d=read('pathcounts67').merge(read('history39_pairs'),on=['pair_id','cohort','repo'],validate='one_to_one',suffixes=('','_old'))
assert len(d)==240 and d.repo.nunique()==24
for side in ['buggy','clean']:
 assert (d['annual_'+side]==d['commits_'+side]).all()
 assert (d['recent_'+side]+d['older_'+side]==d['annual_'+side]).all()
assert len(d[d.locked_cb==d.locked_cc])==39
rows=[]
for tag,q in [('H1',d[d.cohort=='H1']),('H2',d[d.cohort=='H2']),('All',d),('Unflagged',d[d.coverage_warning==0])]:
 for k in ['annual','recent','older','unmarked']:
  f=win(q[k+'_buggy']-q[k+'_clean'])
  delta=f-q.direct_commits_12m
  tb=np.where(q.locked_cb==q.locked_cc,f-q.locked_hist,0)
  rows.append([tag,k,len(q),q.repo.nunique(),sum(f==.5),f.mean(),*stats(by(q,delta)),tb.sum(),*stats(by(q,tb))])
history=save('window',rows,'cohort rule n repos ties pair_mean delta low high extra route rl rh')
print(history[history.cohort=='All'].round(5).to_string(index=False))
# Separate edge return status from recorded fallback and tied predictions
e=read('edge60')
assert len(e)==69984 and not e.duplicated(['source','target','method']).any()
assert np.isfinite(e.accuracy).all() and np.allclose(e.accuracy,(e.wins+.5*e.ties)/e.pairs)
assert e.construct_switch.sum()==0
rows=[]
for m,h in e.groupby('method'):
 assert len(h)==2916 and h.target.nunique()==75
 for k,j in [('reported',h.reported==1),('unflagged',h.reported==0),('unflagged_informative',(h.reported==0)&(h.ties<h.pairs))]:
  u=h[j];a=u.groupby('target').accuracy.mean()
  b=a.groupby(a.index.map(parent)).mean()
  rows.append([m,k,len(u),len(a),len(b),sum(u.ties==u.pairs),b.mean() if len(u) else np.nan])
f=save('strata',rows,'method status edges targets parents tied single')
print(f[(f.edges>0)&((f.tied>0)|(f.status=='reported'))].to_string(index=False))
# Same fitted head, alter length covariate in residualization and penalty together
x=read('scores67')
assert len(x)==9600 and not x.duplicated(['model','head','rule','pair_id']).any()
assert np.isfinite(x[['sb','sc']]).all().all()
orig=read('ablation51_pairs')
tok=read('trunc52_pairs')
def corr(d,s,l):
 group=np.r_[d.repo,d.repo]
 def center(x):
  z=pd.Series(x);return z-z.groupby(group).transform('mean')
 a,b=center(s),center(l)
 return np.corrcoef(a,b)[0,1] if np.ptp(a) and np.ptp(b) else np.nan
rows=[];contrast=[]
for (m,head),q in x.groupby(['model','head']):
 o=orig[(orig.model==m)&(orig['head']==head)].merge(tok[tok.model==m][['pair_id','tokens_buggy','tokens_clean','max_length']],on='pair_id',validate='one_to_one')
 assert len(o)==240 and o.repo.nunique()==24 and (o.groupby('repo').size()==10).all()
 sl=np.log(np.r_[o.sloc_buggy,o.sloc_clean])
 cap=np.log(np.minimum(np.r_[o.tokens_buggy,o.tokens_clean],o.max_length.iloc[0]))
 w={}
 for k,g in q.groupby('rule'):
  z=g.set_index('pair_id').loc[o.pair_id]
  assert (z.repo.values==o.repo.values).all()
  s=np.r_[z.sb,z.sc]
  w[k]=win(z.sb.values-z.sc.values)
  if k in ['base','sloc']:
   assert np.array_equal(w[k],o[('rp' if k=='sloc' else 'base')+'_win'])
  for tag,ix in [('H1',o.cohort=='H1'),('H2',o.cohort=='H2'),('All',o.repo.notna())]:
   j=np.r_[ix,ix]
   rows.append([m,head,k,tag,int(ix.sum()),w[k][ix].mean(),corr(o[ix],s[j],sl[j]),corr(o[ix],s[j],cap[j])])
 for ref in ['base','sloc','tokens']:
  delta=w['cap']-w[ref];a=by(o,delta)
  contrast.append([m,head,ref,*stats(a),exact(a),int((delta!=0).sum()),delta[o.cohort=='H1'].mean(),delta[o.cohort=='H2'].mean()])
cells=save('heads',rows,'model head rule cohort n accuracy r_sloc r_cap')
c=pd.DataFrame(contrast,columns='model head reference delta low high raw changed H1 H2'.split())
c['holm10']=c.groupby('reference').raw.transform(holm)
c['holm30']=holm(c.raw)
c.to_csv('contrasts67.csv',index=False)
print(c[c.reference=='tokens'].round(4).to_string(index=False))
print(cells[(cells.model=='qwen25_coder_3b')&(cells['head']=='linear')].round(4).to_string(index=False))


old=np.load('source_ranks38.npz')
v=np.load('source_delta.npz')
new=np.load('delta60.npz')
mod=np.load('modules.npz')
rows=[]
for t in sorted(parent):
 src=old[t+'/sources'].tolist()
 assert len(set(src))==len(src) and set(src)=={s for s in parent if parent[s]!=parent[t] and s.split('/')[0]!=t.split('/')[0]}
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
  flags=e[(e.method==b)&(e.target==t)].set_index('source').loc[src]
  assert np.allclose((win(d)).mean(axis=1),flags.accuracy.values)
  good=flags.reported.values==0
  useful=good & (d!=0).any(axis=1)
  for label,mask in [('no_flags',good),('informative',useful)]:
   ens=win(d.sum(0,dtype=np.int64)).mean()
   reduced=win(d[mask].sum(0,dtype=np.int64)).mean() if mask.any() else np.nan
   rows.append([t,parent[t],b,label,len(src),sum(mask),ens,reduced])
panel=save('restriction',rows,'target parent method rule n retained full reduced')
summary=[]
for (m,k),u in panel.groupby(['method','rule']):
 v=u[u.retained>0];r=v.groupby('parent')[['full','reduced']].mean()
 summary.append([m,k,u.n.sum()-u.retained.sum(),len(v),len(r),r.full.mean(),r.reduced.mean(),*stats(r.reduced-r.full)])
out=save('fallback',summary,'method rule excluded targets parents full retained delta low high')
print(out[out.excluded>0].round(6).to_string(index=False))

