"""Recompute all estimates from counts and repository-level credit totals. No free text."""
import pandas as pd,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
tags=pd.read_csv('review_counts.csv').category.tolist()
q=pd.read_csv('votes82.csv',keep_default_na=False)
assert ((q.A==q.B)==(q.used=='')).all() and (q.final==q.used.where(q.used!='',q.A)).all()
assert list(q.groupby('wave').n.sum())==[119,121]
assert q.query('wave==2 and C!="" and C!=B').empty
assert (q.used==q.C.where(q.wave==1,q.D)).all()
assert q.loc[q.D!='','n'].sum()==27 and q.loc[(q.D!='')&(q.D==q.A),'n'].sum()==10
assert q.loc[(q.D!='')&(q.D==q.B),'n'].sum()==15
assert q.loc[q.final=='clear_fix','n'].sum()==149
ct=pd.read_csv('ratings82.csv').to_numpy()
assert ct.shape==(24,25) and (ct.sum(1)==10).all()
assert np.array_equal(ct.sum(0).reshape(5,5),q.pivot_table(index='A',columns='B',values='n',aggfunc='sum',fill_value=0).loc[tags,tags])
rng=np.random.default_rng(42)
W=np.vstack([np.ones(24),np.array([np.bincount(s,minlength=24) for s in rng.integers(24,size=(50000,24))])])
m=(W@ct).reshape(-1,5,5)
po=m.trace(axis1=1,axis2=2)/240
pe=(m.sum(1)*m.sum(2)).sum(1)/240**2
k=(po-pe)/(1-pe)
assert np.isfinite(k).all()
def ci(v):
 u=v[1:];u=u[np.isfinite(u)]
 return [v[0],*np.percentile(u,[2.5,97.5]),len(u)]
pd.DataFrame([['agreement',*ci(po)],['kappa',*ci(k)]],columns=['measure','value','low','high','draws']).to_csv('reliability82.csv',index=False)
d=pd.read_csv('blocks82.csv')
models=list(d.columns[3:]);assert len(models)==56
assert not d.duplicated(['block','sample']).any()
groups={a:g.sort_values('block').drop(columns=['sample','block']).to_numpy() for a,g in d.groupby('sample')}
assert np.array_equal(sum(groups[t] for t in tags),groups['all'])
assert np.array_equal(groups['H1_clear']+groups['H2_clear'],groups['clear_fix'])
assert np.array_equal(groups['outside_clear']+groups['clear_fix'],groups['all'])
assert (groups['all'][:,0]==10).all()
for t in tags:assert groups[t][:,0].sum()==q[q.final==t].n.sum()
rows=[]
for a,x in groups.items():
 assert x.shape==(24,57) and (x>=0).all() and (x[:,1:]<=x[:,0:1]).all()
 n=x[:,0].sum()
 boot=W@x
 with np.errstate(invalid='ignore'):r=boot[:,1:]/boot[:,0:1]
 for j,key in enumerate(models):
  rows.append([a,key,n,(x[:,0]>0).sum(),x[:,j+1].sum(),*ci(r[:,j]),*ci(100*(r[:,j]-r[:,0]))[:3]])
s=pd.DataFrame(rows,columns='sample model n repos credits accuracy low high nonempty delta_pp lo_pp hi_pp'.split())
s.to_csv('results82.csv',index=False,float_format='%.13g')
keys=['linear_base','jina_code_v2_linear_base','jina_code_v2_lora_base','qwen25_coder_1_5b_lora_base','judge','astra','claude','astra_break','strong','relaxed']
names=['UniXcoder linear','Jina linear','Jina LoRA','Qwen 1.5B LoRA','Flash','Astra','Opus','Astra on ties','Local, strong','Local, relaxed']
plt.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,sharey=True,figsize=(7,3.35))
fig.subplots_adjust(left=.21,right=.97,bottom=.16,top=.79,wspace=.17)
for j,(a,title) in enumerate([('agreed','A   Both reviewers (126)'),('clear_fix','B   After adjudication (149)')]):
 ax=axes[j];y=np.arange(len(keys));z=s[s['sample']==a].set_index('model').loc[keys]
 print(a,z[['credits','accuracy','delta_pp','lo_pp','hi_pp']].round(4))
 ax.axvline(0,color='#555555',ls=':',lw=1);ax.hlines(y,z.lo_pp,z.hi_pp,color='#333333',lw=1.25)
 ax.scatter(z.delta_pp,y,s=20,c='#A5233B',zorder=3)
 ax.set_title(title,weight='bold',loc='left',fontsize=9.5)
 ax.set(yticks=y,yticklabels=names,ylim=(9.6,-.6),xlim=(-36,26),xticks=[-30,-20,-10,0,10,20],xlabel='Difference from history (pp)')
 assert z.lo_pp.min()>-36 and z.hi_pp.max()<26
 ax.tick_params(length=2)
fig.legend([Line2D([],[],marker='o',lw=0,color='#A5233B'),Line2D([],[],color='#333333')],['Paired difference','95% repository bootstrap interval'],loc='upper center',ncol=2,frameon=False)
fig.savefig('../generated/review82.pdf',metadata={'CreationDate':None});plt.close(fig)

u=pd.read_csv('disputes82.csv',index_col=0)
assert (u.sum()==45).all()
bounds=[]
for name in models:
 vec=np.sort(np.repeat(u.index.to_numpy()/2,u[name].values))
 base=groups['agreed']
 initial=base[:,1+models.index(name)].sum()-base[:,1].sum()
 def curve(v):return 100*(initial+np.r_[0,np.cumsum(v)])/(126+np.arange(46))
 bounds.append([name,curve(vec).min(),curve(vec[::-1]).max()])
a=pd.DataFrame(bounds,columns=['model','minimum_pp','maximum_pp'])
a.to_csv('bounds82.csv',index=False)
print(a[a.model.isin(keys)])
