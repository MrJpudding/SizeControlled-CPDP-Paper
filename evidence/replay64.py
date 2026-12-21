"""Offline direction, missingness and routing audit. Run from evidence after order31."""
import pandas as pd,numpy as np,itertools,json
from pathlib import Path
from scipy.stats import rankdata
def read(f):return pd.read_csv(f,float_precision='round_trip')
w=pd.concat([read(f'src/v17_3_en/data/primary_5seed_gelu_holdout{k}_pairs.csv') for k in (8,2)]).set_index('pair_id')
assert w.index.is_unique and len(w)==240
tie=(w.cb==w.cc).values
hist=w['hist'].values
repo=w.repo.values
allrows=np.ones(len(w),bool)
h1=np.arange(240)<80
groups=[('H1',h1),('H2',~h1),('All',allrows)]
def win(x):return (np.sign(x)+1)/2
def rd(x):
 v=rankdata(np.r_[x,-x])
 return v[:len(x)]-v[len(x):]
def fuse(x,mask):
 out=np.full(len(x),np.nan)
 for name in set(repo[mask]):
  ix=mask&(repo==name)
  a=rankdata(np.r_[w.cb[ix],w.cc[ix]])
  n=ix.sum()
  out[ix]=win(a[:n]-a[n:]+rd(x[ix]))
 return out
def bounds(a,b):
 # Enumerate weak orders of absolute judge margins by adding each possible
 # magnitude in increasing order. State is the set of free pairs assigned.
 n=len(a)
 ref=rankdata(np.r_[b[:,0],b[:,1]])
 h=ref[:n]-ref[n:]
 free=np.flatnonzero(a[:,0]!=a[:,1])
 fixed=np.flatnonzero(a[:,0]==a[:,1])
 fixedmag=abs(a[fixed,0])
 dp={0:(0.,0.)}
 for v in range(101):
  here=fixed[fixedmag==v]
  allow=[j for j,i in enumerate(free) if a[i,0]<=v<=a[i,1] or a[i,0]<=-v<=a[i,1]]
  if not len(here) and not allow:continue
  nxt={}
  for mask,(lo,hi) in dp.items():
   below=int((fixedmag<v).sum())+mask.bit_count()
   for choose in itertools.product([0,1],repeat=len(allow)):
    add=sum(1<<j for j,z in zip(allow,choose) if z)
    if add&mask:continue
    mag=2*below+len(here)+add.bit_count() if v else 0
    x=y=sum(win(h[i]+np.sign(a[i,0])*mag) for i in here)
    for j in allow:
     if add>>j&1:
      i=free[j]
      x+=win(h[i]+(-mag if a[i,0]<=-v<=a[i,1] else mag))
      y+=win(h[i]+(mag if a[i,0]<=v<=a[i,1] else -mag))
    key=mask|add
    mn,mx=nxt.get(key,(np.inf,-np.inf))
    nxt[key]=(min(mn,lo+x),max(mx,hi+y))
  dp=nxt
 return dp[(1<<len(free))-1]
def flip(x):
 v=np.rint(x*2).astype(int)
 z=pd.Series(v).groupby(repo).sum().values
 f=np.array([1],dtype=np.int64)
 for a in abs(z[z!=0]):
  f=np.pad(f,(a,0))+np.pad(f,(0,a))
 return f[abs(2*np.arange(len(f))-len(f)+1)>=abs(z.sum())].sum()/f.sum()
def holm(p):
 o=np.argsort(p)
 return np.minimum(1,np.maximum.accumulate(np.array(p)[o]*np.arange(len(p),0,-1)))[o.argsort()]
h=read('history39_pairs.csv').set_index('pair_id').loc[w.index]
routes={'UniXcoder':w.linear_base.values,'90-day count':h.direct_recent90.values,'Churn':h.direct_churn_12m.values,'Authors':h.direct_authors_12m.values}
c=read('controls64.csv')
assert len(c)==78 and c.complexity.notna().all() and set(c.pair_id)==set(w.index[tie])
for key,label in [('visible','Visible history'),('decay','Weighted fixes'),('complexity','Complexity')]:
 p=c.pivot(index='pair_id',columns='side',values=key).reindex(w.index)
 routes[label]=win((p.buggy-p.clean).fillna(0).values)
for side in ('buggy','clean'):
 m=c[c.side==side].set_index('pair_id')
 assert (m.annual==h.loc[m.index,'commits_'+side]).all()
assert (c.shallow>0).all()
print('empty functions',sum(c.functions==0))
raw=read('flash64.csv')
raw['direction']=raw.direction.str.upper()
assert len(raw)==480 and (raw.score.notna()==raw.valid).all()
assert set(raw.query('cohort==1').pair_id)==set(w.index[h1])
x=raw.pivot(index='pair_id',columns='direction',values='score').loc[w.index,['AB','BA']].values
info={'Flash':(x,w.bidir_score.values,w.judge.values,w.fusion.values)}
for name,k in [('Astra','astra'),('Opus','claude')]:
 p=read('inputs/phase3/pair_scores_pooled24_'+k+'.csv').set_index('pair_id').loc[w.index]
 assert (p.repo==w.repo).all()
 assert np.array_equal(np.isfinite(x).all(1),p.legacy_parse_ok.astype(bool))
 z=p[['ab_score','ba_score']].values.astype(float)
 z[~p[['ab_ok','ba_ok']].values.astype(bool)]=np.nan
 info[name]=(z,p.pair_score.values,p.win.values,p.fusion_win.values)
common=np.logical_and.reduce([np.isfinite(z[0]).all(1) for z in info.values()])
assert common.sum()==216
ledger=[];sensitivity=[];orders=[];scenarios={};rows=[]
for name,(z,score,orig,fu) in info.items():
 ab,ba=z.T
 ok=np.isfinite(z).all(1)
 assert np.all((z[np.isfinite(z)]%1==0)&(z[np.isfinite(z)]>=0)&(z[np.isfinite(z)]<=100))
 half=np.nan_to_num(ab,nan=50)-np.nan_to_num(ba,nan=50)
 neutral=np.where(ok,half,0)
 archived=np.where(h1,neutral,half)
 assert np.array_equal(archived,2*score-100) and np.array_equal(win(archived),orig) and np.array_equal(fuse(archived,allrows),fu),name
 lo=np.nan_to_num(ab,nan=0)-np.nan_to_num(ba,nan=100)
 hi=np.nan_to_num(ab,nan=100)-np.nan_to_num(ba,nan=0)
 ranges=np.c_[lo,hi]
 routes[name]=win(neutral)
 for i,pid in enumerate(w.index):
  ledger.append([name,pid,repo[i],1 if h1[i] else 2,int(tie[i]),ab[i],ba[i],int(ok[i]),archived[i],neutral[i],half[i],lo[i],hi[i]])
 for tag,ix in groups:
  j=ix&ok
  A=ab[j]-50;B=50-ba[j]
  first=np.r_[A,-B]
  orders.append([name,tag,int(ix.sum()),int(j.sum()),np.isnan(z[ix]).sum(),int((tie&ix&~ok).sum()),win(A).mean(),win(B).mean(),sum(A*B>0),sum(A*B<0),sum(A*B==0),sum(first>0),sum(first<0),sum(first==0),win(first).mean(),first.mean(),np.abs(A-B).mean(),np.median(np.abs(A-B))])
  limits=np.zeros(2)
  for k in sorted(set(repo[ix])):
   sub=ix&(repo==k)
   limits+=bounds(ranges[sub],w.loc[sub,['cb','cc']].values)
  for rule,vals in [('archive',archived),('neutral',neutral),('half',half),('common',neutral)]:
   q=ix&common if rule=='common' else ix
   sensitivity.append([name,tag,rule,q.sum(),win(vals[q]).mean(),fuse(vals,q)[q].mean(),np.where(tie[q],win(vals[q]),hist[q]).mean(),hist[q].mean()])
  for side,vals,num in [('lower',lo,0),('upper',hi,1)]:
   sensitivity.append([name,tag,side,ix.sum(),win(vals[ix]).mean(),limits[num]/ix.sum(),np.where(tie[ix],win(vals[ix]),hist[ix]).mean(),hist[ix].mean()])
 missing=np.flatnonzero(tie&~ok)
 opts=[np.unique(win(np.arange(lo[i],hi[i]+1))) for i in missing]
 scenarios[name]=[]
 for choice in itertools.product(*opts):
  val=win(neutral);val[missing]=choice
  delta=np.where(tie,val-hist,0)
  scenarios[name].append((delta.sum(),flip(delta)))
for name,credit in routes.items():
 for tag,ix in groups:
  u=ix&tie
  delta=np.where(tie,credit-hist,0)[ix]
  r=pd.Series(delta).groupby(repo[ix]).sum()
  ix2=np.random.default_rng(42).integers(len(r),size=(50000,len(r)))
  low,high=np.quantile(r.values[ix2].sum(1)*100/ix.sum(),[.025,.975])
  rows.append([name,tag,ix.sum(),u.sum(),(credit[u]==1).sum(),(credit[u]==.5).sum(),(credit[u]==0).sum(),delta.sum(),delta.mean()*100,low,high,hist[ix].mean()+delta.mean()])
old=read('families62.csv').query("family=='ties' and test=='flip'")
assert old.iloc[:,3].tolist()==['Tie UniXcoder linear','Tie Linear +R+P','Tie MLP','Tie MLP +R+P','Tie Flash','Tie Astra','Tie Opus']
adj=[]
for mode,choices in [('neutral',[[(0,flip(np.where(tie,routes[k]-hist,0)))] for k in info]),('completion',list(scenarios.values()))]:
 for n,comb in enumerate(itertools.product(*choices)):
  ps=[*old.raw.iloc[:4],*[v[1] for v in comb]]
  for key,(net,p),a in zip(info,comb,holm(ps)[4:]):
   adj.append([mode,n,key,net if mode=='completion' else (routes[key][tie]-.5).sum(),p,a])
def save(name,rows,cols):
 t=pd.DataFrame(rows,columns=cols.split())
 t.to_csv(name+'64.csv',index=False)
 return t
save('directions',ledger,'judge pair_id repo cohort tie ab ba complete archive neutral half lower upper')
o=save('orders',orders,'judge cohort n valid missing incomplete_ties ab ba same opposite tied first second equal first_share bias mean_absolute_gap median_absolute_gap')
d=save('sensitivity',sensitivity,'judge cohort rule n direct fusion route history')
r=save('gains',rows,'policy cohort n ties wins draws losses net per100 low high accuracy')
a=save('adjust',adj,'mode scenario judge net raw holm')
print(o.round(4).to_string(index=False))
print(d.query("cohort=='All'").round(5).to_string(index=False))
print(r.query("cohort=='All'").round(4).to_string(index=False))
print(a.groupby(['mode','judge'])[['net','raw','holm']].agg(['min','max']))


import re
out=Path('../generated')
lines=[r'\begin{table*}[!t]\centering\footnotesize',r'\caption{Breaking the 39 history ties. Net credit is the change from half credit per tie. The last two columns use all 240 pairs, including 201 unchanged decisions.}\label{t:gains64}',r'\setlength{\tabcolsep}{5pt}\begin{tabular}{@{}lrrrrrrr@{}}\toprule',r'Second score & W/T/L & Net H1 & Net H2 & Net total & Per 100 [95\% CI] & Astra minus row (pp) [95\% CI] \\ \midrule']
comparisons=[]
for name in ['90-day count','Churn','Authors','Visible history','Weighted fixes','Complexity','UniXcoder','Flash','Astra','Opus']:
 if name in ['UniXcoder','Flash']:lines.append(r'\midrule')
 t=r[r.policy==name].set_index('cohort')
 x=t.loc['All']
 diff=pd.Series(np.where(tie,routes['Astra']-routes[name],0)).groupby(repo).sum().values
 sims=np.random.default_rng(42).choice(diff,(50000,24)).sum(1)/2.4
 l,u=np.quantile(sims,[.025,.975])
 comparisons.append([name,diff.sum()/2.4,l,u])
 last=('%+.2f [%+.2f, %+.2f]'%(diff.sum()/2.4,l,u)) if name!='Astra' else '---'
 lines.append(r'%s & %d/%d/%d & $%+.1f$ & $%+.1f$ & $%+.1f$ & $%+.2f [%+.2f, %+.2f]$ & $%s$\\'%(name,x.wins,x.draws,x.losses,t.loc['H1','net'],t.loc['H2','net'],x.net,x.per100,x.low,x.high,last if last!='---' else r'\text{---}'))
save('paired',comparisons,'policy delta low high')
def write(name,lines,note):
 (out/(name+'64.tex')).write_text('\n'.join(lines+[r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{.95\textwidth}\footnotesize '+note+r'\end{minipage}',r'\end{table*}'])+'\n',encoding='utf8')
write('gains',lines,r'H1 and H2 contain 8 and 31 history ties, respectively. W/T/L counts wins, ties and losses against the proxy label. Incomplete judge pairs retain half credit in both cohorts. Marginal percentile intervals resample 24 repositories jointly across policies (50,000 draws, seed 42). These exploratory contrasts do not account for selection among policies.')
lines=[r'\begin{table*}[!t]\centering\footnotesize',r'\caption{Sensitivity to missing judge responses. Each entry is accuracy. Only the common subset changes the denominator and the files available for ranking.}\label{t:missing64}',r'\begin{tabular}{@{}llrrrrrrr@{}}\toprule',r'Judge & Use & Missing/480 & Complete/240 & Archive & Neutral & Fill 50 & Common (216) & Attainable (240)\\\midrule']
for name in info:
 if name!='Flash':lines.append(r'\midrule')
 x=o[(o.judge==name)&(o.cohort=='All')].iloc[0]
 for key,title in [('direct','Alone'),('route','Ties only'),('fusion','Batch ranks')]:
  v=d[(d.judge==name)&(d.cohort=='All')].set_index('rule')[key]
  lines.append(r'%s & %s & %d & %d & %.5f & %.5f & %.5f & %.5f & $[%.5f,%.5f]$\\'%(name,title,x.missing,x.valid,v.archive,v.neutral,v.half,v.common,v.lower,v.upper))
write('missing',lines,r'Neutral discards both directions if either fails. Fill 50 replaces only failed directions. Archive uses Neutral in Holdout-1 and Fill 50 in Holdout-2. Common reranks within the retained files. The last column varies missing responses over integers from 0 to 100, keeping observed responses fixed. Each range is specific to its row and excludes sampling uncertainty.')
p=out/'order31.tex'
s=p.read_text(encoding='utf8')
s=re.sub(r" \(excluding Astra's 11 incomplete pairs.*?fields\)",'',s)
if 'Flash (Pooled)' not in s:
 block=[]
 for x in o[o.judge=='Flash'].itertuples():
  tag={'H1':'Holdout-1','H2':'Holdout-2','All':'Pooled'}[x.cohort]
  counts=' & '.join(r'%d (%.1f\%%)'%(v,100*v/x.valid) for v in [x.same,x.opposite,x.tied])
  block.append(r'Flash (%s) & %d/%d & %.4f & %.4f & $%+.2f$ & %s & %d/%d/%d & %.4f & $%+.2f$\\'%(tag,x.valid,x.n,x.ab,x.ba,100*(x.ab-x.ba),counts,x.first,x.second,x.equal,x.first_share,x.bias))
 s=s.replace('Astra (Holdout-1)', '\n'.join(block+[r'\midrule','Astra (Holdout-1)']))
p.write_text(s,encoding='utf8')

