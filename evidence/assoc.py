"""Post hoc cross-implementation description. No sampling of implementations or test of an algorithm population."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.findfont(font_manager.FontProperties(family='Times New Roman'),fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
d=pd.read_csv('expanded_cells.csv',float_precision='round_trip')
s=pd.read_csv('expanded_estimates.csv',float_precision='round_trip')
rr=[]
for method,g in d.groupby('method'):
 for subset,x in [('all',g),('same_C',g[g.error<=1e-10]),('ten_pairs',g[g.pairs>=10])]:
  z=x.groupby('parent')[['A','B','C','archive']].mean()
  rr.append((method,subset,len(x),len(z),z.B.mean()-z.A.mean(),z.C.mean()-z.B.mean(),z.C.mean()-z.archive.mean(),x.rho.median()))
r=pd.DataFrame(rr,columns='method subset n k selection assignment drift rho'.split())
r.to_csv('expanded_sensitivity.csv',index=False)
for subset,x in r.groupby('subset'):
 print(subset,x.n.min(),x.k.min(),(x.selection.abs()>x.assignment.abs()).sum(),spearmanr(x.rho,-x.selection).statistic,x.drift.abs().max())
for tag,x in [('all',s),('extra',s[s.extension==1])]:
 print(tag,'rank association signed',spearmanr(x.rho,-x.selection).statistic,'absolute',spearmanr(x.absrho,abs(x.selection)).statistic)
 print('excluding one at a time',np.percentile([spearmanr(x.drop(i).rho,-x.drop(i).selection).statistic for i in x.index],[0,100]))
fig,(a,b)=plt.subplots(1,2,figsize=(7.02,2.75),gridspec_kw={'wspace':.25})
fig.subplots_adjust(left=.078,right=.98,bottom=.21,top=.78)
for ax,title in zip((a,b),('A   Size association and selection','B   Selection and assignment')):
 ax.set_title(title,loc='left',fontsize=10,fontweight='bold',pad=8)
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#dedede',lw=.55)
 ax.axhline(0,color='#555555',lw=.7)
 ax.tick_params(length=2,pad=3)
 ax.axvline(0,color='#777777',lw=.6,ls=':')
for e,g in s.groupby('extension'):
 sty=dict(s=23,marker='D' if e else 'o',lw=.8,edgecolor='#A5233B' if e else '#303030',facecolor='#A5233B' if e else 'white',label='Additional 19' if e else 'Initial nine',zorder=4)
 a.scatter(g.rho,-100*g.selection,**sty)
 b.scatter(-100*g.selection,100*g.assignment,**sty)
a.set(xlabel='Median score–size correlation',ylabel='Selection loss (pp)')
b.set(xlabel='Selection loss (pp)',ylabel='Assignment change (pp)')
a.margins(x=.085,y=.14);b.margins(x=.09,y=.14)
fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.026),handletextpad=.3)
fig.savefig('../generated/association.pdf',metadata={'CreationDate':None});plt.close(fig)


assert len(s)==28 and len(d)==2100
gap=s.selection.abs()-s.assignment.abs()
assert (gap>0).sum()==28 and (gap>.01).sum()==26
assert (s.selection<0).sum()==23 and (d.selection.abs()>d.assignment.abs()).sum()==1793
assert int(s['diff'].sum())==45 and int(s.query('extension == 1')['diff'].sum())==41
assert all(x.selection.abs().gt(x.assignment.abs()).all() for _,x in r.groupby('subset'))
assert round(spearmanr(s.rho,-s.selection).statistic,3)==.937

# Common parent draws retain dependence across rules. Frequencies are descriptive.
g=d.groupby(['parent','method'])[['selection','assignment']].mean()
idx=np.random.default_rng(42).integers(39,size=(50000,39))
w=np.array([np.bincount(v,minlength=39) for v in idx])/39
z=np.abs(w@g.selection.unstack().to_numpy())-np.abs(w@g.assignment.unstack().to_numpy())
counts=(z>0).sum(axis=1)
assert np.array_equal(np.quantile(counts,[.025,.5,.975]),[25,27,28])
assert sum(counts==28)==18795
pd.DataFrame({'rules':np.arange(29),'draws':np.bincount(counts,minlength=29)}).to_csv('expanded_joint.csv',index=False)
for name,a in d.groupby('method'):
 for weights in (None,a.pairs):
  assert abs(np.average(a.selection,weights=weights))>abs(np.average(a.assignment,weights=weights))
