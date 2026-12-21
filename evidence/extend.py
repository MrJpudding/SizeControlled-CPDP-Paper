"""Extra sensitivity analyses. Run from evidence/."""
from render import *
rng=np.random.default_rng(2026)
draws=1000
models=['ManualDown_Size','TargetOnly_MeanRank','HDP_Random_LR']
controls=[]
fixed_rng=np.random.default_rng(2027)
A=[];nsub=[0,0];nfull=[0,0]
for (fam,pr),g0 in t.groupby(['family','project']):
 key=fam+'/'+pr
 loc=M[key+'/ManualDown_Size'].flatten()
 y=M[key+'/y'].flatten()
 P=g0.pos_row_idx.to_numpy();N=g0.neg_row_idx.to_numpy()
 assert np.array_equal(loc[P],g0.loc_pos) and np.array_equal(loc[N],g0.loc_neg)
 def replace_at_length(ix,label):
  nfull[label]+=int((y==label).sum())
  perm=np.tile(ix,(draws,1))
  for length in np.unique(loc[ix]):
   at=np.flatnonzero(loc[ix]==length)
   pool=np.flatnonzero((loc==length)&(y==label))
   assert len(at)<=len(pool)
   if len(pool)>1:
    if len(pool)>len(at):nsub[label]+=len(at)
    perm[:,at]=rng.permuted(np.broadcast_to(pool,(draws,len(pool))),axis=1)[:,:len(at)]
  assert (loc[perm]==loc[ix]).all() and (y[perm]==label).all()
  assert (np.diff(np.sort(perm,axis=1),axis=1)>0).all()
  return perm
 R=replace_at_length(P,1);S=replace_at_length(N,0)
 def within(ix):
  arr=np.tile(ix,(draws,1))
  for length in np.unique(loc[ix]):
   at=np.flatnonzero(loc[ix]==length)
   if len(at)>1:arr[:,at]=fixed_rng.permuted(np.broadcast_to(ix[at],(draws,len(at))),axis=1)
  assert (loc[arr]==loc[ix]).all() and (np.sort(arr,axis=1)==np.sort(ix)).all()
  return arr
 X=within(P);Y=within(N)
 for kind,u,v in [('retained',X,Y),('positive',R,Y),('negative',X,S),('both',R,S)]:
  def wins(m):
   z=M[key+'/'+m].flatten()
   return .5+.5*np.sign(z[u]-z[v]).mean(axis=1)
  controls.append([pm[key],kind,*(wins(models[2])-wins(models[1]))])
 for m in models:
  scores=M[key+'/'+m].flatten()
  acc=.5+.5*np.sign(scores[R]-scores[S]).mean(axis=1)
  A.append([key,pm[key],m,*acc])
redraw=pd.DataFrame(A,columns=['target','parent','model',*range(draws)]).drop(columns='target').groupby(['model','parent']).mean()
redraw.to_csv('redraw.csv')
control=pd.DataFrame(controls,columns=['parent','mode',*range(draws)]).groupby(['mode','parent']).mean().groupby('mode').mean()
assert np.allclose(control.loc['both'],redraw.loc[models[2]].mean()-redraw.loc[models[1]].mean())
control.to_csv('identity_controls.csv')
for k,x in control.iterrows(): print('control',k,'lower',sum(x<0),'ties',sum(x==0),'central',np.quantile(x,[.025,.5,.975]),'mean',x.mean())
print('eligible for replacement neg,pos',nsub,'denominators',nfull)
for m in models:
 J=e.loc[m]; K=redraw.loc[m]
 print(m,'percentiles',np.quantile(K.mean(),[.025,.5,.975]),'sd',K.mean().std(),'A>B',(J.A>J.B).sum(),'C>B',(J.C>J.B).sum(),'C=B',(J.C==J.B).sum(),'C<B',(J.C<J.B).sum())
 print('parent range',J.C.min(),J.C.max(),'med',J.C.median(),'deletion',((J.C.sum()-J.C)/38).agg(['min','max']).to_list())
print('lead reversals', (redraw.loc[models[2]].mean()<redraw.loc[models[1]].mean()).sum())
print('activity')
for subset in [w.cc==0,w.cc>0,(w.cc>0)&(w.cb>0)]:
 print(sum(subset),w[subset].buggy_is_shorter.sum(),w[subset].repo.nunique(),w[subset][['hist','linear_base','judge','fusion']].mean().to_list())
H=w['hist'];same=H==.5
losses=[]
for lab,key in [('Flash','judge'),('Astra','astra'),('Opus','claude')]:
 Y=entries[lab+' + history'];U=routes[key]
 assert (U[same]==Y[same]).all()
 d=Y-H
 print(lab,'tie gain',d[same].sum(),'nontie net',d[~same].sum(),'n changed',sum((d!=0)&~same),'gains',d[H==0].sum(),'losses',d[H==1].sum())
 print('fusion minus routing',stats(Y,U))
 print(pd.crosstab(H,Y))
 losses.append([lab,*[str(sum((H==x)&(Y==yy))) for x in (0,.5,1) for yy in (0,.5,1)],f'{d[~same].sum():+.1f}',f'{d[same].sum():+.1f}',f'{d.sum():+.1f}'])
print('repository differences')
for lab in ['Flash','UniXcoder linear','Flash + history','Astra + history']:
 d=(entries[lab]-H).groupby(w.repo).mean()
 print(lab,d.idxmax(),d.max(),d.idxmin(),d.min(),(d>0).sum(),(d==0).sum(),(d<0).sum())
print('checks for length and frozen models')
for p in (r/'06_phase4_modern_lora_outputs/per_model').glob('*pooled24*.csv'):
 h=read(p).set_index('pair_id').loc[w.index]
 rep=[]
 for sd in (42,1024,2026):
  scores=h[[f'raw_score_buggy_{sd}',f'raw_score_clean_{sd}']].to_numpy()
  for grp in h.groupby('repo').indices.values():
   x=scores[grp];scores[grp]=(x-x.mean())/x.std()
  rep.append(scores)
 b,c=np.mean(rep,axis=0).T
 assert (.5+.5*np.sign(b-c)==h.win).all()
 print(p.stem, np.corrcoef(np.r_[b,c],np.log(np.r_[w.sloc_buggy,w.sloc_clean]))[0,1]**2)
table('moves','Outcomes after adding a judge to history by batch fusion. The three triplets count pairs. The last columns give changes in win equivalents.',r'Judge & L & T & W & L & T & W & L & T & W & Strict & Tied & Total',losses,r'From left to right the triplets condition on a history loss, tie and win. Within each triplet L, T and W denote the resulting loss, tie and win. Strict includes both initial wins and initial losses. Each tie earns one half.')

