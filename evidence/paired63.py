"""Offline replay using the six matched Jina frozen controls and archived LoRA scores."""
import numpy as np,pandas as pd,json,hashlib
from pathlib import Path
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=json.loads(Path('audit63.json').read_text())
assert digest('scores63.npz')==cfg['scores'] and digest('locked63.json')==cfg['lock']
data=np.load('scores63.npz',allow_pickle=False)
locked=json.loads(Path('locked63.json').read_text())
assert len(locked)==6
seeds=[42,1024,2026]
panels=['holdout1','holdout2']
def join(s):return np.concatenate([data[k+'_'+s] for k in panels])
ids=join('ids');tokens=join('tokens')
assert tokens.shape==(480//2,2) and len(set(ids))==240 and len(data['holdout1_ids'])==80
both=(tokens<=2048).all(1)
assert both.sum()==51 and (tokens>2048).sum()==352
ext=Path('inputs/r/06_phase4_modern_lora_outputs/per_model')
summary=[];votes=[];logs=[];arms={}
def zscores(raw,mask):
 z=np.full_like(raw,np.nan,dtype=float)
 for repo in sorted(set(repos[mask])):
  ix=mask&(repos==repo)
  a=raw[ix].astype(float)
  z[ix]=(a-a.mean())/a.std() if a.std() else 0.
 return z
def credit(x):return .5+.5*np.sign(x[:,0]-x[:,1])
def report(cond,seed,scope,select,a,b):
 a=credit(a)[select];b=credit(b)[select]
 assert np.isfinite(a+b).all()
 g=pd.DataFrame(dict(repo=repos[select],gap=b-a)).groupby('repo').gap.agg(['sum','size','mean'])
 K=len(g)
 ix=np.random.default_rng(42).integers(K,size=(50000,K))
 samples=g['sum'].values[ix].sum(1)/g['size'].values[ix].sum(1)
 low,high=np.quantile(samples,[.025,.975])*100
 summary.append([cond,seed,scope,len(a),K,a.mean(),b.mean(),100*(b-a).mean(),low,high,100*g['mean'].mean(),int(sum(b>a)),int(sum(b<a)),int(sum(b==a)),(b-a).sum()])
for cond in ['lora_base','lora_rp']:
 model='jina_code_v2_'+cond
 ref=pd.read_csv(ext/('pair_scores_pooled24_'+model+'.csv'),float_precision='round_trip').set_index('pair_id').loc[ids]
 repos=ref.repo.to_numpy()
 assert len(set(repos))==24 and not set(repos[:80])&set(repos[80:]) and len(set(repos[:80]))==8
 allrows=np.ones(240,bool)
 zz=[[],[]];short=[[],[]]
 for seed in seeds:
  tag=model+'_'+str(seed)
  run,=[r for r in locked if r['condition']==cond and r['seed']==seed]
  train,dev=map(set,[run['train'],run['dev']])
  assert (len(train),len(dev))==(17,4) and not train&dev and not (train|dev)&set(repos)
  tr,va=map(set,[run['train_pairs'],run['dev_pairs']])
  assert len(tr|va)==200 and not tr&va and not set(ids)&(tr|va)
  assert abs(np.diff(run['initial']).item())<1e-6
  for role in ['frozen','lora']:
   hist=run[role+'_history']
   assert all(e['skipped_updates']==0 for e in hist)
   best=max(hist,key=lambda e:(e['dev_accuracy'],-e['dev_loss']))
   assert best['epoch']==run[role+'_epoch'] and (len(hist)==10 or len(hist)==best['epoch']+3)
  logs.append([cond,seed,len(tr),len(va),run['frozen_epoch'],run['lora_epoch'],*run['initial'],run['frozen_hash'],run['lora_hash']])
  a,b=[join(k+'_'+tag) for k in ['frozen','lora']]
  assert np.array_equal(b,ref[['raw_score_buggy_'+str(seed),'raw_score_clean_'+str(seed)]].values.astype(np.float32))
  assert np.array_equal(tokens,ref[['token_count_buggy_'+str(seed),'token_count_clean_'+str(seed)]].values)
  for k,x in enumerate((a,b)):
   zz[k].append(zscores(x,allrows))
   short[k].append(zscores(x,both))
  report(cond,seed,'all',allrows,a,b)
  report(cond,seed,'neither',both,a,b)
  for i,pid in enumerate(ids):
   votes.append([cond,seed,pid,repos[i],1 if i<80 else 2,*tokens[i],*a[i],*b[i],credit(a)[i],credit(b)[i]])
 a,b=[np.mean(z,axis=0) for z in zz]
 assert np.allclose(b,ref[['score_buggy','score_clean']].values,rtol=0,atol=1e-12)
 assert np.array_equal(credit(b),ref.win)
 arms[cond]=(a,b)
 for group,mask in [('all',allrows),('H1',np.arange(240)<80),('H2',np.arange(240)>=80),('neither',both),('any',~both),('one',(tokens>2048).sum(1)==1),('both',(tokens>2048).all(1))]:
  report(cond,'ensemble',group,mask,a,b)
 report(cond,'ensemble','neither_restandardized',both,*[np.mean(z,axis=0) for z in short])
 for i,pid in enumerate(ids):
  votes.append([cond,'ensemble',pid,repos[i],1 if i<80 else 2,*tokens[i],*a[i],*b[i],credit(a)[i],credit(b)[i]])
for k,name in enumerate(['frozen','lora']):
 report(name+'_penalty','ensemble','all',allrows,arms['lora_base'][k],arms['lora_rp'][k])
def save(key,rows,cols):
 x=pd.DataFrame(rows,columns=cols.split());x.to_csv(key+'63.csv',index=False)
 return x
d=save('paired',summary,'condition seed scope n K reference comparator delta_pp lo hi macro_delta_pp up down unchanged net')
save('votes',votes,'condition seed pair_id repo cohort tokens_b tokens_c frozen_b frozen_c lora_b lora_c frozen_credit lora_credit')
save('splits',logs,'condition seed train_n dev_n frozen_epoch lora_epoch initial_frozen initial_lora frozen_sha256 lora_sha256')
print(d.round(4).to_string(index=False))

out=[r"""\begin{table*}[tp]\centering
\caption{Matched Jina comparison. Within each row the two fits share a 2,048-token limit, split, scoring head design, penalty and selection rule. Differences subtract the frozen control from LoRA in percentage points. The last column counts pairs receiving higher, unchanged or lower win credit under LoRA.}
\label{t:paired63}\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrrrrrcr@{}}\toprule
Loss & Seed & Pairs & Repos. & Epochs & Frozen & LoRA & Change & 95\% interval & Higher / same / lower\\\midrule"""]
for part,scope in [('A. All external pairs','all'),('B. Neither file truncated','neither')]:
 out.append(r'\multicolumn{10}{@{}l}{\textit{'+part+r'}}\\')
 for cond,name in [('lora_base','Base'),('lora_rp','+P')]:
  rows=d[(d.condition==cond)&(d.scope==scope)]
  assert len(rows)==4
  for x in rows.itertuples():
   ep='--'
   if x.seed!='ensemble':
    z=next(r for r in locked if r['seed']==x.seed and r['condition']==cond)
    ep=f"{z['frozen_epoch']} / {z['lora_epoch']}"
   out.append(f'{name} & {x.seed} & {x.n} & {x.K} & {ep} & {x.reference:.4f} & {x.comparator:.4f} & $ {x.delta_pp:+.2f}$ & $[{x.lo:+.2f},{x.hi:+.2f}]$ & {x.up} / {x.unchanged} / {x.down}'+r'\\')
  if name=='Base':out.append(r'\addlinespace')
 if scope=='all':out.append(r'\midrule')
out.append(r"""\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{.95\textwidth}\footnotesize
Epochs list frozen then adapted checkpoints. Ensembles average standardized file scores across the three seeds before scoring pairs. Panel B restricts evaluation after standardization. Intervals resample repositories jointly for both methods, retaining their pair counts (50,000 draws, seed 42). These marginal intervals condition on the fitted models and do not measure variation over new training samples.
\end{minipage}\end{table*}""")
Path('../generated/paired63.tex').write_text('\n'.join(out)+'\n','utf8')

roster=pd.read_csv('roster63.csv')
assert len(roster)==roster.pair_id.nunique()==200 and roster.repo.nunique()==21
langs=roster.drop_duplicates('repo').groupby('language').repo.apply(lambda x:sorted(x)).to_dict()
assert set(langs)=={'java','python'}
for run in locked:
 rng=np.random.default_rng(run['seed'])
 for _ in range(10000):
  dev={str(repo) for group in langs.values() for repo in rng.choice(group,2,replace=False)}
  idx=roster.repo.isin(dev)
  if (~idx).sum()%8==0:break
 assert run['dev']==sorted(dev) and run['train']==sorted(set(roster.repo)-dev)
 assert roster.pair_id[idx].tolist()==run['dev_pairs'] and roster.pair_id[~idx].tolist()==run['train_pairs']

