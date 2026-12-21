"""Parent weights for matched credit; recompute DL heterogeneity within draws."""
import numpy as np,pandas as pd
from pathlib import Path
def read(p):return pd.read_csv(p,float_precision='round_trip')
c=read('expanded_cells.csv').set_index(['target','method'])
meta=read('provenance60.csv').set_index('method')
P=read(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
packs=[np.load(f+'.npz') for f in ('modules','additional25','expanded_scores')]
rows=[]
for (f,j),g in P.groupby(['family','project']):
 t=f+'/'+j
 credits={}
 for m in meta.index:
  key=t+'/'+m
  y=next(z[key].ravel() for z in packs if key in z.files)
  credits[m]=(1+np.sign(y[g.pos_row_idx.values]-y[g.neg_row_idx.values]))/2
  assert abs(credits[m].mean()-c.at[(t,m),'C'])<1e-12
 credits['gap']=credits['HDP_Random_LR']-credits['TargetOnly_MeanRank']
 for m,x in credits.items():
  support=np.arange(-2 if m=='gap' else 0,3)/2
  counts=np.array([(x==k).sum() for k in support])
  assert counts.sum()==len(x)
  for a in [.1,.5,1.]:
   prob=(counts+a)/(len(x)+len(counts)*a)
   var=prob@((support-prob@support)**2)/len(x)
   rows.append([t,c.loc[t].parent.iloc[0],m,a,len(x),x.mean(),var])
rel=pd.DataFrame(rows,columns='target parent method alpha n credit variance'.split())
assert len(rel)==75*29*3
for m in ['HDP_Random_LR','TargetOnly_MeanRank']:
 assert (c.xs(m,level='method').error<1e-10).all()
rel.to_csv('release66.csv',index=False)
z=rel.groupby(['method','alpha','parent']).agg(n=('n','sum'),credit=('credit','mean'),variance=('variance','sum'),R=('n','size')).reset_index()
z.variance/=z.R**2
idx=np.random.default_rng(42).integers(39,size=(50000,39))
F=np.zeros((50000,39))
np.add.at(F,(np.arange(len(F))[:,None],idx),1)
def dl(y,v):
 w=1/v
 Q=w@(y-w@y/w.sum())**2
 return max(0,(Q-38)/(w.sum()-w@w/w.sum()))
results=[]
for (m,a),q in z.groupby(['method','alpha']):
 assert len(q)==39
 y=q.credit.values;v=q.variance.values
 n=q.n.values
 assert sum(n)==15428 and min(v)>0
 tau=dl(y,v)
 for rule,w in [('equal',np.ones(39)),('log',np.log1p(n)),('precision',1/v),('random',1/(v+tau))]:
  if a!=.5 and rule!='random':continue
  est=w@y/w.sum()
  if rule=='random':
   b=1/v
   total=F@b
   mu=F@(b*y)/total
   Q=F@(b*y*y)-total*mu**2
   t=np.maximum(0,(Q-38)/(total-(F@(b*b))/total))
   W=F/(v+t[:,None])
   sim=W@y/W.sum(axis=1)
   for i in (0,42,99):
    ix=idx[i];tw=1/(v[ix]+dl(y[ix],v[ix]))
    assert abs(sim[i]-np.average(y[ix],weights=tw))<1e-11
  else:sim=(F@(w*y))/(F@w)
  low,high=np.quantile(sim,[.025,.975])
  results.append([m,a,rule,est,low,high,tau if rule=='random' else 0,w.max()/w.sum(),w.sum()**2/(w@w)])
  z.loc[q.index,rule]=w/w.sum()
z.to_csv('parent66.csv',index=False)
r=pd.DataFrame(results,columns='method alpha rule estimate low high tau2 max_weight effective'.split())
r.to_csv('weights66.csv',index=False)
print(r[r.method.isin(['gap','HDP_Random_LR','TargetOnly_MeanRank'])].round(6).to_string(index=False))
lines=[r'\begin{table*}[!t]\centering\footnotesize',r'\caption{Sensitivity of matched concordance to parent weights. The last column weights Random LR minus target mean rank directly. Brackets give marginal 95\% parent bootstrap intervals.}\label{t:weights66}',r'\setlength{\tabcolsep}{5pt}\begin{tabular}{@{}lrrr@{}}\toprule',r'Parent weight & Random LR & Target mean rank & Paired gap (pp)\\\midrule']
for k,title in [('equal','Equal'),('log',r'$\log(1+n)$'),('precision','Inverse variance'),('random','Random effects')]:
 vals=[]
 for m in ['HDP_Random_LR','TargetOnly_MeanRank','gap']:
  x=r[(r.method==m)&(r.alpha==.5)&(r.rule==k)].iloc[0]
  f=np.array([x.estimate,x.low,x.high])
  vals.append(('$%+.2f\\;[%+.2f,%+.2f]$'%tuple(100*f)) if m=='gap' else ('$%.4f\\;[%.4f,%.4f]$'%tuple(f)))
 lines.append(' & '.join([title]+vals)+r'\\')
lines.extend([r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{.94\textwidth}\footnotesize Each parent contributes its mean across releases and $n$ is its total pair count. Precision weights depend on the outcome. In the last two rows, the paired gap can differ from the difference between the two separately weighted means. We resample 39 parents 50,000 times and refit the between-parent variance in each random-effects draw.\end{minipage}',r'\end{table*}'])
Path('../generated/weights66.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')

