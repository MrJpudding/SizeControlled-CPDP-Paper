"""Arithmetic from aggregate review data. Does not regenerate private ratings."""
import numpy as np,pandas as pd
x=pd.read_csv('review_counts.csv',index_col=0)
y=pd.read_csv('review_totals.csv',index_col=0).resolved
assert x.shape==(5,5) and list(x.index)==list(x.columns)==list(y.index)
a=x.sum(1);b=x.sum(0);hits=np.diag(x);n=int(a.sum())
assert n==y.sum()==119 and hits.sum()==101 and np.all(y>=hits)
p=hits.sum()/n;q=a@b/n**2
assert q<1
out=pd.DataFrame(dict(first=a,second=b,same=hits,specific=2*hits/(a+b).replace(0,np.nan),adjudicated=y-hits,resolved=y))
out.to_csv('review_agreement.csv')
print('Agreement, kappa',p,(p-q)/(1-q))
assert round((p-q)/(1-q),3)==.742
d=pd.read_csv('review_credits.csv')
assert not d.duplicated(['sample','model']).any() and len(d)==300
assert (d.wins.between(0,d.n)).all() and (2*d.wins%1==0).all()
assert (d.groupby('sample').model.nunique()==50).all()
assert d.groupby('sample').n.first().to_dict()==dict(all119=119,both_clear=65,clear_fix=76,clear_ties=24,functional_change=18,non_functional=22)
d['accuracy']=d.wins/d.n
d.to_csv('review_rates.csv',index=False)
t=d.pivot(index='sample',columns='model',values='wins')
for k in ['judge','astra','claude']:
 assert t.loc['clear_fix',k+'_break']==t.loc['clear_fix','hist']-12+t.loc['clear_ties',k]
print(t[['hist','linear_base','astra','astra_break']])
