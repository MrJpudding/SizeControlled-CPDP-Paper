"""Run in evidence/. All comparisons are retrospective."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats as st
from scipy.optimize import brentq
def read(f):return pd.read_csv(f,float_precision='round_trip')
def pair(f):return read(f).set_index('pair_id',verify_integrity=True)
w=pd.concat([pair('src/v17_3_en/data/primary_5seed_gelu_holdout%d_pairs.csv'%i) for i in [8,2]])
assert w.index.is_unique and len(w)==240 and (w.groupby('repo').size()==10).all()
cohort=w.repo.isin(w.repo.iloc[:80])
assert cohort.sum()==80
def align(x):
 assert x.index.is_unique and set(x.index)==set(w.index)
 x=x.loc[w.index]
 assert x.repo.equals(w.repo)
 return x
S={'History':w['hist'],'UniXcoder linear':w.linear_base,'Linear +R+P':w.linear_rp,'MLP':w.mlp_base,'MLP +R+P':w.mlp_rp,'Flash':w.judge,'Flash + history':w.fusion}
for k,n in [('astra','Astra'),('claude','Opus')]:
 x=align(pair('inputs/phase3/pair_scores_pooled24_'+k+'.csv'))
 S[n]=x.win
 S[n+' + history']=x.fusion_win
for f in sorted(Path('inputs/r/06_phase4_modern_lora_outputs/per_model').glob('*pooled24*.csv')):
 S[('Jina' if 'jina' in f.name else 'Qwen 1.5B')+' LoRA'+(' +P' if 'rp.' in f.name else '')]=align(pair(f)).win
ext=list(S)
assert len(ext)==15
for f in sorted(Path('inputs/phase2').glob('*holdout1*.csv')):
 x=align(pd.concat([pair(f),pair(str(f).replace('holdout1','holdout2'))]))
 for h in ['linear_base','linear_rp','mlp_base','mlp_rp']:S[f.stem[21:]+' '+h]=x['primary_'+h]
heads=list(S)[15:]
assert len(heads)==20
routes=ext[1:5]+['Flash','Astra','Opus']
for k in routes:S['Tie '+k]=w['hist'].where(w.cb!=w.cc,S[k])
S['Chance']=pd.Series(.5,index=w.index)
scores=pd.DataFrame(S)
assert scores.isin([0,.5,1]).all().all()
U=(2*scores).groupby(w.repo).sum().astype(int)
h1=U.index.isin(w.repo.iloc[:80])
assert h1.sum()==8 and len(U)==24
U.assign(cohort=np.where(h1,1,2)).to_csv('units62.csv')
def counts(n,size):
 ix=np.random.default_rng(42).integers(n,size=(50000,size))
 return np.stack([np.bincount(i,minlength=n) for i in ix])
P=counts(24,24)
rng=np.random.default_rng(42)
F=np.zeros_like(P)
for z in [h1,~h1]:
 n=z.sum()
 F[:,z]=np.stack([np.bincount(i,minlength=n) for i in rng.integers(n,size=(50000,n))])
assert np.all(F[:,h1].sum(1)==8) and np.all(F[:,~h1].sum(1)==16)
def exact(v):
 v=np.asarray(v,dtype=np.int64)
 c=np.array([1],dtype=np.int64)
 for a in abs(v[v!=0]):
  q=np.zeros(len(c)+a,dtype=np.int64)
  q[a:]=c;q[:-a]+=c
  c=q
 assert int(c.sum())==2**np.count_nonzero(v)
 return c[abs(2*np.arange(len(c))-len(c)+1)>=abs(v.sum())].sum()/c.sum()
def test(v):
 x=v[v!=0]
 signed=2*st.rankdata(abs(x))*np.sign(x)
 assert np.all(signed==signed.round())
 return len(x),st.wilcoxon(x,method='approx',correction=False).pvalue,exact(signed)
def intervals(z):
 a,z2=np.quantile(z,[.025,.975])
 return [a,z2]
def tint(x):return list(st.t.interval(.95,len(x)-1,loc=x.mean(),scale=st.sem(x)))
rows=[]
def compare(k,ref):
 if (k,ref) in seen:return
 seen.add((k,ref))
 v=(U[k]-U[ref]).to_numpy()
 x=v*5.
 rows.append([k,ref,x.mean(),x[h1].mean(),x[~h1].mean(),*intervals((P@v)*5/24),*intervals((F@v)*5/24),*tint(x),*test(v),exact(v),exact(v[h1]),exact(v[~h1])])
seen=set()
for k in S:
 if k!='Chance':compare(k,'Chance')
 if k not in ['History','Chance']:compare(k,'History')
blocks=[('Flash',ext[7:11]),('Flash + history',ext[8:11:2]),('History',ext[7:11]),('Chance',ext[7:11]),('Chance',ext[11:]),('History',ext[11:])]
for ref,ks in blocks:
 for k in ks:compare(k,ref)
for k in ['Flash','Astra','Opus']:compare(k+' + history',k)
adapt=[]
for i,name in [(11,'jina_code_v2'),(13,'qwen25_coder_1_5b')]:
 for k,ref in [(ext[i],name+' linear_base'),(ext[i+1],name+' linear_base'),(ext[i+1],ext[i])]:
  compare(k,ref);adapt.append((k,ref))
for k in routes:
 if k!='Astra':compare('Tie Astra','Tie '+k)
compare('Astra + history','Tie Astra')
compare('Astra','Tie Astra')
cols='method reference gap H1 H2 pooled_lo pooled_hi fixed_lo fixed_hi t_lo t_hi nonzero asym rank flip flip_H1 flip_H2'
res=pd.DataFrame(rows,columns=cols.split()).set_index(['method','reference'])
res.to_csv('contrasts62.csv')
legacy=read('expanded_cells.csv').groupby(['parent','method']).archive.mean().unstack()
meta=read(next(Path('inputs/p04').glob('legacy_28*.csv'))).set_index('method')
assert np.allclose(legacy.mean(),meta.loc[legacy.columns].mean_39,rtol=0,atol=1e-12)
L=counts(39,39);rows=[]
for ref in ['HDP_Random_LR','TargetOnly_MeanRank']:
 for k in legacy.columns:
  if k==ref:continue
  x=(legacy[k]-legacy[ref]).round(12).values
  rows.append([k,ref,x.mean()*100,*intervals(L@(x*100)/39),*tint(x*100),*test(x)])
leg=pd.DataFrame(rows,columns='method reference gap pooled_lo pooled_hi t_lo t_hi nonzero asym rank'.split()).set_index(['method','reference'])
leg.to_csv('legacy62.csv')
def holm(x):
 order=np.argsort(x)
 return np.minimum(1,np.maximum.accumulate(x[order]*np.arange(len(x),0,-1)))[order.argsort()]
out=[]
def family(tag,ds,items):
 a=ds.loc[items].copy()
 assert len(items)==len(set(items))
 for typ in ['asym','rank']+(['flip'] if ds is res else []):
  p=a[typ].values
  out.extend([[tag,len(items),typ,k,r,v,h,b] for (k,r),v,h,b in zip(items,p,holm(p),st.false_discovery_control(p))])
for i,(ref,ks) in enumerate(blocks):family('block'+str(i+1),res,[(k,ref) for k in ks])
for ref in ['History','Chance']:
 family('heads_'+ref,res,[(k,ref) for k in heads])
 family('expanded_'+ref,res,[(k,ref) for k in S if k not in ['Chance',ref] and (ref=='History' or not k.startswith('Tie '))])
family('ties',res,[('Tie '+k,'History') for k in routes])
family('judges',res,[(k,r) for r,ks in blocks[:2] for k in ks])
family('adapters',res,adapt)
family('later',leg,[(k,'HDP_Random_LR') for k in read('inputs/ext.csv').model.unique()])
for ref in ['HDP_Random_LR','TargetOnly_MeanRank']:family('all_'+ref,leg,[(k,ref) for k in legacy.columns if k!=ref])
fam=pd.DataFrame(out,columns='family n test method reference raw Holm BH'.split())
fam.to_csv('families62.csv',index=False)
v=(U['Astra + history']-U.History).to_numpy()
boot=P@v*5/24
sd=np.std(v*5,ddof=1)
crit=st.t.ppf(.975,23)
def power(mu):
 nc=mu*np.sqrt(24)/sd
 return 1-st.nct.cdf(crit,23,nc)+st.nct.cdf(-crit,23,nc)
mde=brentq(lambda mu:power(mu)-.8,0,15)
a=pd.DataFrame([dict(K=24,df=23,sd=sd,se_boot=boot.std(ddof=1),normal_mde=boot.std(ddof=1)*(st.norm.ppf(.975)+st.norm.ppf(.8)),t_mde=mde,power=power(mde))])
a.to_csv('power62.csv',index=False)
print(a.to_string(index=False))
print(fam[(fam.method.isin(['HDP_ENTL_2023','Tie Astra','Astra + history']))&(fam.test!='asym')].round(6).to_string(index=False))

stage=read('expanded_cells.csv').groupby(['parent','method'])[['A','E','B','C']].mean()
rows=[]
for k,z in stage.groupby(level='method'):
 for a,b in [('E','A'),('B','E'),('B','A'),('C','B')]:
  y=(z[a]-z[b]).to_numpy()*100
  rows.append([k,a+'-'+b,y.mean(),*intervals(L@y/39),*tint(y)])
pd.DataFrame(rows,columns='method contrast gap pooled_lo pooled_hi t_lo t_hi'.split()).to_csv('stages62.csv',index=False)

