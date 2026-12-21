from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,friedmanchisquare
from itertools import combinations
e=Path('.')
def read(n):return pd.read_csv(n+'.csv',float_precision='round_trip')
c=read('expanded_cells')
assert len(c)==2100 and not c.duplicated(['target','method']).any()
assert np.allclose(c.B-c.A,c.selection) and np.allclose(c.C-c.B,c.assignment)
print('archive vs C max',abs(c.C-c.archive).max())
p=c.groupby(['parent','method']).archive.mean().unstack()
meta=read('provenance60').set_index('method')
assert p.shape==(39,28) and set(p)==set(meta.index)
assert c.drop_duplicates('target').pairs.sum()==15428
stats=[]
for tag,cols in [('all',p.columns),('exclude_fixed',p.columns.drop('ManualDown_Size')),('exclude_proxies',meta.index[meta.role!='proxy']),('exclude_fixed_and_proxies',meta.index[meta.role!='proxy'].drop('ManualDown_Size')),('variants_only',meta.index[meta.role=='variant'])]:
 x=p[cols].round(12).values
 n,k=x.shape
 f,prob=friedmanchisquare(*x.T)
 ranks=rankdata(-x,axis=1)
 T=sum(sum(b**3-b for b in np.unique(row,return_counts=True)[1]) for row in x)
 W=12*((ranks.sum(0)-n*(k+1)/2)**2).sum()/(n*n*(k**3-k)-n*T)
 assert abs(f/n/(k-1)-W)<1e-12
 stats.append([tag,n,k,f,prob,W])
print(stats)
pd.DataFrame(stats,columns='scope parents methods Friedman asymptotic_p Kendall_W'.split()).to_csv('rank_sensitivity.csv',index=False)
assert round(stats[0][3],2)==84.61
idx=np.random.default_rng(42).integers(39,size=(50000,39))
leg=read('legacy62')
fam=read('families62')
z=fam[(fam.test=='rank')&fam.family.str.startswith('all_')]
tab=leg.merge(z[['reference','method','raw','Holm']],on=['reference','method'],validate='one_to_one')
assert len(tab)==54
for r in tab.itertuples():
 x=(p[r.method]-p[r.reference]).round(12).values
 lo,hi=np.quantile(x[idx].mean(axis=1)*100,[.025,.975])
 assert np.allclose([lo,x.mean()*100,hi],[r.pooled_lo,r.gap,r.pooled_hi],atol=1e-9,rtol=0)
 x=x[x!=0]
 ranks=np.rint(2*rankdata(abs(x))).astype(int)
 counts=np.array([1],dtype=np.int64)
 for k in ranks:counts=np.convolve(counts,np.r_[1,np.zeros(k-1,dtype='int64'),1])
 cutoff=min(ranks[x>0].sum(),ranks[x<0].sum())
 assert abs(min(1,2*counts[:cutoff+1].sum()/2**len(x))-r.raw)<1e-12
for ref,t in tab.groupby('reference'):
 u=t.sort_values('raw')
 assert np.allclose(np.minimum(1,np.maximum.accumulate(u.raw.values*np.arange(27,0,-1))),u.Holm)
 print(ref,u[['method','gap','Holm']].head(2))
tab['name']=tab.method.map(meta.name)
tab['role']=tab.method.map(meta.role)
tab.to_csv('forest_data.csv',index=False)


assert (c.error>1e-10).sum()==45
refit=c.groupby(['parent','method']).C.mean().unstack()
tab['refit_gap']=[100*(refit[x.method]-refit[x.reference]).mean() for x in tab.itertuples()]
print('sign reversals',tab[tab.gap*tab.refit_gap<0][['method','reference','gap','refit_gap']])
tab.to_csv('forest_data.csv',index=False)
p=pd.read_csv(e/'expanded_cells.csv',float_precision='round_trip').groupby(['parent','method']).archive.mean().unstack()
names=meta
rows=[];gaps=[]
for scope,remove in [('all',[]),('exclude_fixed',['ManualDown_Size']),('exclude_proxies',list(names.index[names.role=='proxy'])),('exclude_fixed_and_proxies',['ManualDown_Size',*names.index[names.role=='proxy']])]:
 d=p.drop(columns=remove)
 x=(2*rankdata(-d.round(12).values,axis=1)).astype(np.int16)
 rng=np.random.default_rng(42)
 sims=np.concatenate([np.ptp(rng.permuted(np.broadcast_to(x,(500,*x.shape)),axis=2).sum(axis=1),axis=1) for _ in range(100)])
 totals=x.sum(axis=0)
 cut=np.quantile(sims,.95)
 a=0
 for i,j in combinations(range(len(totals)),2):
  g=abs(totals[i]-totals[j])
  a+=g>cut
  gaps.append([scope,d.columns[i],d.columns[j],g/78,int(g>cut)])
 rows.append([scope,len(totals),cut/78,a,len(totals)*(len(totals)-1)//2])
print(rows)
pd.DataFrame(rows,columns='scope k q95 exceeded comparisons'.split()).to_csv('permutation.csv',index=False)
pd.DataFrame(gaps,columns='scope first second abs_rank_gap exceeded'.split()).to_csv('rank_gaps.csv',index=False)

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'font.size':10,'text.color':'#252525','axes.unicode_minus':True})
t=read('forest_data')
meta=read('dictionary66')
groups=[('Target only',meta[meta.unit=='target']),('Transfer controls',meta[(meta.unit=='edge')&(meta.role=='control')]),('Local transfer variants',meta[(meta.unit=='edge')&(meta.role=='variant')]),('Proxies',meta[meta.role=='proxy'])]
fig=plt.figure(figsize=(10.2,8.55))
ink='#272625';red='#A5233B'
fig.text(.017,.96,'Matched concordance relative to two reference rules',size=15,weight='bold')
fig.text(.017,.932,'39 parent projects    /    75 datasets    /    15,428 matched pairs',size=11)
for j,(ref,title) in enumerate([('TargetOnly_MeanRank','Target mean rank'),('HDP_Random_LR','Random LR')]):
 x0=.192+j*.403
 ax=fig.add_axes([x0,.135,.22,.735])
 ax.set(xlim=(-17,9),ylim=(31.65,-.55),yticks=[],xticks=[-15,-10,-5,0,5])
 ax.tick_params(axis='x',length=2,labelsize=9)
 ax.spines[['top','right','left']].set_visible(False)
 ax.axvline(0,color='#777777',lw=.75,zorder=1)
 ax.set_xlabel('Difference (percentage points)',size=10,labelpad=1)
 ax.text(0,1.02,title,transform=ax.transAxes,weight='bold',size=11)
 def label(x,y,txt,**kw):ax.text(x,y,txt,ha='right',va='center',transform=ax.get_yaxis_transform(),clip_on=False,**kw)
 label(1.32,-1.18,'Gap',weight='bold')
 label(1.68,-1.18,'Holm p',weight='bold')
 u=t[t.reference==ref].set_index('method')
 i=0
 for heading,grp in groups:
  if j==0:
   ax.axhspan(i-.46,i+.46,xmin=-.80,xmax=3.55,facecolor='#F1EFEC',clip_on=False,zorder=2)
   ax.text(-.78,i,heading,transform=ax.get_yaxis_transform(),weight='bold',va='center',clip_on=False)
  else:ax.axhspan(i-.46,i+.46,xmin=0,xmax=1.72,facecolor='#F1EFEC',clip_on=False,zorder=2)
  for z in grp.itertuples():
   i+=1
   if not j:label(-.055,i,z.display)
   if z.method==ref:
    label(1.68,i,'Reference',style='italic')
    continue
   r=u.loc[z.method]
   gap=100*(p[z.method]-p[ref])
   loo=(gap.sum()-gap)/38
   ax.plot([r.pooled_lo,r.pooled_hi],[i,i],lw=.9,color=ink)
   ax.plot([loo.min(),loo.max()],[i,i],lw=3.6,color=red,solid_capstyle='butt')
   ax.plot(r.gap,i,'o',color='white',mec=red,mew=1.15,ms=4.4,zorder=4)
   assert r.pooled_lo>=-17 and r.pooled_hi<=9
   label(1.32,i,f'{r.gap:+.2f}'.replace('-','−'))
   label(1.68,i,f'{r.Holm:.3f}',weight='bold' if r.Holm<.05 else 'normal')
  i+=1
 assert i==32
for i,line in enumerate(['Circles show parent means. Thin lines show marginal 95% bootstrap intervals. Thick bars span the 39 leave-one-parent-out means.',
'Positive values favor the row. Each column adjusts 27 two-sided exact signed-rank tests using Holm’s procedure.']):
 fig.text(.017,.047-i*.021,line,size=10)
fig.savefig('../generated/paired_forest.pdf')
plt.close(fig)
