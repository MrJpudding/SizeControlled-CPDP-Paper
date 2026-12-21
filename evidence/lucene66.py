from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,friedmanchisquare
from itertools import combinations
e=Path('.')
def read(n):return pd.read_csv(n+'.csv',float_precision='round_trip')
orig=read('inputs/ext')
orig['target']=orig.family+'/'+orig.project
fix=read('inputs/p04/affected_4targets_before_after')
src=Path('inputs/p04')
def read(f):return pd.read_csv(f,float_precision='round_trip')
def roc_auc_score(y,sc):
 pos=sc[y==1];n=len(pos)
 return (rankdata(sc)[y==1].sum()-n*(n+1)/2)/(n*(len(sc)-n))
M=read('lucene_modules66.csv')
B=np.load('modules.npz')
P=read(next((e/'inputs').rglob('stage1_matched_pairs_detail.csv')))
rows=[];details=[];modules=[]
for t in fix.target.unique():
 y=B[t+'/y'].ravel().astype(int);loc=B[t+'/ManualDown_Size'].ravel()
 g=P[P.family+'/'+P.project==t]
 i=g.pos_row_idx.values;j=g.neg_row_idx.values
 for r in fix[fix.target==t].itertuples():
  if r.method in set(orig.model):
   sub=M[(M.target==t)&(M.method==r.method)].sort_values('row')
   assert np.array_equal(sub.row,np.arange(len(y))) and np.array_equal(y,sub.label) and np.array_equal(loc,sub['loc'])
   sc=sub.score.values
   diff=sc[i]-sc[j]
   paired=(diff>0).mean()+.5*(diff==0).mean()
   assert paired==r.after_paired and len(i)==r.n_pairs and np.isfinite(sc).all()
   modules.append(pd.DataFrame(dict(target=t,method=r.method,row=np.arange(len(y)),label=y,loc=loc,score=sc)))
   row=dict(target=t,model=r.method,auc_full=roc_auc_score(y,sc),auc_paired=paired,n_files=len(y),n_pairs=len(i))
   for bins,name in [(3,'tertile'),(10,'decile')]:
    code=pd.qcut(rankdata(loc,method='average'),q=bins,labels=False,duplicates='drop')
    scores=[];weights=[]
    for k in np.unique(code):
     mask=code==k
     n=mask.sum();p=y[mask].sum();ok=0<p<n
     auc=roc_auc_score(y[mask],sc[mask]) if ok else np.nan
     details.append([t,r.method,name,int(k),n,p,n-p,p*(n-p),auc,n if ok else 0])
     if ok:scores.append(auc);weights.append(n)
    row['auc_'+name]=np.average(scores,weights=weights) if weights else .5
    row['denom_'+name]=sum(weights)
   rows.append(row)
print('48 corrected matched scores verified')
out=pd.DataFrame(rows)
new=pd.concat([orig[~orig.target.isin(fix.target)],out],ignore_index=True)
assert len(new)==900 and len(out)==48 and not new.duplicated(['target','model']).any()
summary=read(src/'post2018_12methods_stratification_2916edges.csv').set_index('method')
metrics=['full','tertile','decile','paired']
cols=['auc_'+k for k in metrics]
diff=new.groupby('model')[cols].mean().values-summary.sort_index()[[k+'_75' for k in metrics]].values
print('max errors',np.abs(diff).max(axis=0))
assert np.max(abs(diff))<1e-12
out.to_csv('lucene_48.csv',index=False)
pd.DataFrame(details,columns='target model strata bin n positive negative comparisons auc weight'.split()).to_csv('lucene_bins.csv',index=False)
new[['target','model',*cols]].sort_values(['target','model']).to_csv('corrected_900.csv',index=False)


v=pd.read_csv('corrected_900.csv',float_precision='round_trip')
means=v.groupby('model')[['auc_full','auc_tertile','auc_decile','auc_paired']].mean()
lines=(Path('../generated/post.tex')).read_text(encoding='utf8').splitlines()
names=pd.read_csv(e/'provenance60.csv').set_index('method')
for model,y in means.iterrows():
 name=names.at[model,'name'].replace('-',' ')
 line=next(x for x in lines if x.replace('-',' ').startswith(name+' &'))
 assert [t.strip() for t in line.split('&')[1:5]]==[f'{z:.4f}' for z in y],name
print('Stratification table: 48 printed values match')
m=pd.read_csv('lucene_modules66.csv',float_precision='round_trip')
bins=pd.read_csv('lucene_bins.csv',float_precision='round_trip')
print(len(m),len(bins))
for (t,method),g in m.groupby(['target','method']):
 def auc(g):
  neg=np.sort(g.score[g.label==0])
  pos=g.score[g.label==1]
  return (np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).mean()/(2*len(neg))
 z=v[(v.target==t)&(v.model==method)].iloc[0]
 assert abs(auc(g)-z.auc_full)<1e-12
 for name,k in [('tertile',3),('decile',10)]:
  w=bins[(bins.model==method)&(bins.target==t)&(bins.strata==name)].set_index('bin')
  codes=pd.qcut(g['loc'].rank(),k,labels=False,duplicates='drop')
  for n,sub in g.groupby(codes):
   assert len(sub)==w.at[n,'n']
   if w.at[n,'weight']:assert abs(auc(sub)-w.at[n,'auc'])<1e-12
  assert abs((w.auc*w.weight).sum()/w.weight.sum()-z['auc_'+name])<1e-12
print('all corrected bins matched')
