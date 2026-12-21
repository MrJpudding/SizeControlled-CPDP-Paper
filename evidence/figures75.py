"""Final chart revisions, after earlier exhibits and numerical audits."""
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
mpl.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#898989','axes.titleweight':'bold','axes.titlesize':10,'axes.unicode_minus':True})
red='#A5233B';ink='#252525';mid='#737373';grey='#E6E6E6'
def finish(fig,k):
 fig.savefig('../generated/'+k+'.pdf',metadata={'CreationDate':None});plt.close(fig)
def read(f):return pd.read_csv(f+'.csv',float_precision='round_trip')
def txt(x):return x.replace('-','−')
def guide(ax,axis='x'):
 ax.set_axisbelow(True);ax.grid(axis=axis,color=grey,lw=.55);ax.tick_params(length=2)
def leg(fig,markers,labels,y):
 fig.legend(markers,labels,frameon=False,ncol=len(labels),loc='upper center',bbox_to_anchor=(.5,y),fontsize=8.6)
def mark(marker,c,filled=True):
 return Line2D([],[],ls='',marker=marker,mec=c,mfc=c if filled else 'white',ms=5)
d=read('expanded_cells')
lr=d[d.method=='HDP_Random_LR'].groupby('parent').agg(dict(A='mean',E='mean',B='mean',C='mean',pairs='sum')).sort_values('pairs',kind='stable')
assert lr.index[0]=='SOFTLAB/ar3' and lr.iloc[0].pairs==1 and lr.iloc[0].C==lr.iloc[0].B==0
assert len(lr)==39 and lr.pairs.sum()==15428
fig,ax=plt.subplots(1,3,figsize=(7.06,3.05),sharey=True)
fig.subplots_adjust(left=.08,right=.985,bottom=.19,top=.77,wspace=.16)
for j,a in enumerate(ax):
 key=['ManualDown_Size','TargetOnly_MeanRank','HDP_Random_LR'][j]
 q=d[d.method==key].groupby('parent').agg(dict(A='mean',E='mean',B='mean',C='mean',pairs='sum')).loc[lr.index]
 assert q.pairs.equals(lr.pairs)
 a.set_title(['A   Size','B   Target mean rank','C   Random LR'][j],loc='left')
 a.set(ylim=(-.045,1.0),xlim=(-.22,3.22),xticks=range(4),xticklabels=['A','E','B','C'],yticks=np.arange(0,1.1,.2))
 a.set_xlabel('Evaluation stage')
 a.axhline(.5,c=mid,lw=.65,ls=':')
 guide(a,'y')
 for t,r in q.iterrows():
  vals=r.iloc[:4]
  a.plot(range(4),vals,color='#888888',alpha=.54,lw=.56)
  a.scatter(range(4),vals,s=6+6*np.log10(r.pairs),color=ink,alpha=.39,linewidths=0,zorder=2)
 a.plot(range(4),q.iloc[:,:4].mean(),color=red,marker='D',ms=3.7,lw=1.7,zorder=4)
 if j==2:a.annotate('ar3 (one pair)',(2.52,.00),(.04,.105),arrowprops=dict(arrowstyle='-',lw=.7,color=ink),fontsize=8.3)
ax[0].set_ylabel('Concordance')
leg(fig,[mark('o',ink),mark('D',red),Line2D([],[],ls=':',color=mid)],['Parent project','Mean of 39 parents','Chance'],1.01)
finish(fig,'stages')
# Keep the two rules aligned on every draw and every parent.
fig,ax=plt.subplots(1,2,figsize=(7.04,2.65))
fig.subplots_adjust(left=.08,right=.985,bottom=.21,top=.84,wspace=.28)
ids=[str(i) for i in range(1000)]
ledger=[]
for j,(f,title) in enumerate([('decomposition','A   Change exact partners'),('redraw','B   Resample file identities')]):
 z=read(f).groupby(['model','parent'])[ids].mean()
 diff=z.loc['HDP_Random_LR']-z.loc['TargetOnly_MeanRank']
 assert diff.shape==(39,1000)
 vals=100*diff.mean().values
 print(f,'negative zero positive',sum(vals<0),sum(vals==0),sum(vals>0),vals.min(),vals.max(),np.quantile(vals,[.025,.975]))
 ledger.extend([[f,i,v] for i,v in enumerate(vals)])
 a=ax[j]
 step=.025 if not j else .05
 r=(np.ceil(np.max(abs(vals))/step)+1)*step
 bins=np.arange(-r,r+step/2,step)
 counts,edges=np.histogram(vals,bins)
 assert counts.sum()==1000
 a.bar(edges[:-1],counts,width=step*.98,align='edge',color=[red if u<-step*.5 else ink for u in edges[:-1]],edgecolor='white',lw=.25)
 a.axvline(0,c=ink,ls='--',lw=.9)
 a.set_title(title,loc='left')
 a.set_ylabel('Draws');a.set_xlabel('Random LR minus target rank (pp)')
 a.set_xlim(-r,r);a.set_ylim(0,max(counts)*1.2)
 a.text(.025,.93,f'Negative: {sum(vals<0):,}',ha='left',va='top',transform=a.transAxes,color=red)
 guide(a,'y')
pd.DataFrame(ledger,columns=['experiment','draw','gap_pp']).to_csv('differences75.csv',index=False,float_format='%.12g')
finish(fig,'selection')
meta=read('dictionary66').set_index('method')
z=d.groupby(['method','parent'])[['A','C']].mean().groupby(level=0).mean()
fig,ax=plt.subplots(1,2,figsize=(7.05,4.35))
fig.subplots_adjust(left=.17,right=.98,bottom=.12,top=.835,wspace=.7)
for j,a in enumerate(ax):
 a.set_title(['A   Controls and local variants','B   Other variants and proxies'][j],loc='left',fontsize=9)
 ms=meta.index[:14] if not j else meta.index[14:]
 for i,m in enumerate(ms):
  row=z.loc[m]
  a.plot([row.A,row.C],[i,i],c=mid,lw=1)
  a.scatter(row.A,i,marker='o',s=21,ec=ink,fc='white',zorder=3)
  a.scatter(row.C,i,marker='D',s=14,color=red,zorder=4)
 a.set(yticks=range(14),yticklabels=meta.loc[ms,'display'],xlim=(.35,.91),xticks=[.4,.5,.6,.7,.8,.9],ylim=(13.5,-.5))
 assert z.loc[ms].min().min()>=.35 and z.loc[ms].max().max()<=.91
 a.tick_params(axis='y',labelsize=8)
 a.axvline(.5,c=mid,ls=':');guide(a);a.set_xlabel('Mean concordance')
leg(fig,[mark('o',ink,False),mark('D',red)],['Full positive-length sample (A)','Matched pairs (C)'],1.0)
finish(fig,'legacy_shift')

w=pd.concat([read(f'src/v17_3_en/data/primary_5seed_gelu_holdout{i}_pairs') for i in [8,2]]).set_index('pair_id')
q=read('decisions71').set_index('pair_id').loc[w.index]
assert np.array_equal(w['hist'],q.history)
entries={'History':q.history,'UniXcoder linear':w.linear_base,'Linear +R+P':w.linear_rp,'MLP':w.mlp_base,'MLP +R+P':w.mlp_rp,'Flash':w.judge,'Flash + history':w.fusion}
for model in ['astra','claude']:
 h=read(f'inputs/phase3/pair_scores_pooled24_{model}').set_index('pair_id').loc[w.index]
 lab='Astra' if model=='astra' else 'Opus'
 entries[lab]=h.win;entries[lab+' + history']=h.fusion_win
for path in sorted(Path('inputs/r/06_phase4_modern_lora_outputs/per_model').glob('*pooled24*.csv')):
 lab=('Jina' if 'jina' in path.name else 'Qwen 1.5B')+' LoRA'+(' +P' if 'rp.' in path.name else '')
 entries[lab]=pd.read_csv(path).set_index('pair_id').loc[w.index].win
fig,ax=plt.subplots(1,2,figsize=(7.05,3.05))
fig.subplots_adjust(left=.164,right=.98,bottom=.17,top=.785,wspace=.72)
for a,keys,title in [(ax[0],['History','UniXcoder linear','Linear +R+P','MLP','MLP +R+P','Flash','Flash + history'],'A   Baseline systems'),(ax[1],['Jina LoRA','Jina LoRA +P','Qwen 1.5B LoRA','Qwen 1.5B LoRA +P','Astra','Opus','Astra + history','Opus + history'],'B   Exploratory systems')]:
 for i,k in enumerate(keys):
  val=entries[k];x=val[w.buggy_is_shorter].mean();y=val[~w.buggy_is_shorter].mean()
  assert .43<=min(x,y)<=max(x,y)<=.73
  a.plot([x,y],[i,i],lw=1,c=mid)
  a.scatter(x,i,s=20,color=ink,zorder=3);a.scatter(y,i,s=34,marker='^',ec=red,fc='none',lw=1.15,zorder=4)
 a.set(yticks=range(len(keys)),yticklabels=keys,xlim=(.43,.73),ylim=(len(keys)-.5,-.5),xlabel='Pair accuracy',xticks=np.arange(.45,.71,.05))
 a.set_title(title,loc='left');a.tick_params(labelsize=8);guide(a);a.axvline(.5,c=mid,ls=':')
leg(fig,[mark('o',ink),mark('^',red,False)],['Touched file shorter (120 pairs)','Touched file longer (120 pairs)'],1.01)
finish(fig,'directions')
fig,ax=plt.subplots(1,2,figsize=(7.05,2.69),sharey=True)
fig.subplots_adjust(left=.13,right=.98,bottom=.20,top=.75,wspace=.18)
names={'codet5p_110m_emb':'CodeT5+','jina_code_v2':'Jina','qwen25_coder_1_5b':'Qwen 1.5B','qwen25_coder_3b':'Qwen 3B','starcoder2_3b':'StarCoder2'}
cor=[]
for j,head in enumerate(['linear','mlp']):
 a=ax[j]
 for i,(key,lab) in enumerate(names.items()):
  k=read(f'inputs/phase2/pair_scores_holdout2_{key}')
  length=np.log(np.r_[k.sloc_buggy,k.sloc_clean])
  vals=[np.corrcoef(length,np.r_[k[p+'_sb'],k[p+'_sc']])[0,1] for p in [f'primary_{head}_base',f'primary_{head}_rp']]
  cor.append([key,head,*vals])
  assert max(abs(np.array(vals)))<.51
  a.plot(vals,[i,i],c=mid,lw=1.3)
  a.scatter(vals[0],i,marker='o',ec=ink,fc='white',zorder=3,s=34)
  a.scatter(vals[1],i,c=red,s=15,marker='D',zorder=4)
 a.set(yticks=range(5),yticklabels=names.values(),xlim=(-.53,.53),xticks=[-.5,-.25,0,.25,.5],ylim=(4.5,-.55),xlabel='Correlation with log length')
 a.set_title(['A   Linear head','B   MLP head'][j],loc='left');guide(a);a.axvline(0,c=mid,ls=':')
leg(fig,[mark('o',ink,False),mark('D',red)],['Base','Residualization and penalty (+R+P)'],1.01)
finish(fig,'probe_shift')
co=pd.DataFrame(cor,columns=['encoder','head','base','rp'])
assert (co.rp.abs()>co.base.abs()).sum()==8
co.to_csv('signed75.csv',index=False,float_format='%.14g')
print(co.round(3).to_string(index=False))
# Show signed net credits separately for each cohort with an identical axis.
g=(w.cb-w.cc).abs()
bucket=pd.cut(g,[-1,0,1,3,np.inf],labels=['0','1','2–3','4+'])
assert list(bucket.value_counts(sort=False))==[39,48,74,79]
fig,ax=plt.subplots(2,3,figsize=(7.05,3.97),sharey=True,sharex=True)
fig.subplots_adjust(left=.13,right=.98,top=.90,bottom=.15,hspace=.2,wspace=.16)
records=[]
for j,judge in enumerate(['Flash','Astra','Opus']):
 delta=entries[judge+' + history']-q.history
 assert np.array_equal(entries[judge+' + history'],q[judge+'_batch'])
 for i,tag in enumerate(['H1','H2']):
  a=ax[i,j];mask=q.cohort==tag
  y=delta[mask].groupby(bucket[mask],observed=False).sum()
  for b,(grp,v) in enumerate(y.items()):
   records.append([tag,judge,grp,int(((bucket==grp)&mask).sum()),v])
   a.bar(b,v,color=red if v<0 else ink,width=.56)
   a.text(b,v+(.25 if v>=0 else -.25),txt(f'{v:+g}') if v else '0',va='bottom' if v>=0 else 'top',ha='center',fontsize=8.7)
  if not i:a.set_title(judge+' + history')
  if j==0:a.set_ylabel(['Holdout-1','Holdout-2'][i]+'\nNet credits')
  if i:a.set_xlabel('Commit gap')
  a.set(xticks=range(4),xticklabels=list(y.index),ylim=(-10,10),yticks=[-8,-4,0,4,8])
  a.axhline(0,c=mid,lw=.7);guide(a,'y')
rr=pd.DataFrame(records,columns=['cohort','judge','gap','n','net'])
print(rr.pivot(index=['cohort','judge'],columns='gap',values='net'))
assert rr.net.abs().max()==8
rr.to_csv('cohorts75.csv',index=False)
finish(fig,'gaps')
fig,axes=plt.subplots(1,2,figsize=(7.05,2.85),sharey=True)
fig.subplots_adjust(left=.099,right=.897,top=.79,bottom=.18,wspace=.4)
for j,a in enumerate(axes):
 for i,rule in enumerate(['Linear','Flash','Astra','Opus']):
  if rule=='Linear':x=w.linear_base if not j else w.linear_base.where(w.cb==w.cc,q.history)
  else:x=q[rule+('_tie' if j else '_batch')]
  vec=(x-q.history).groupby(w.repo).mean().to_numpy()*100
  lo,hi=np.percentile(np.random.default_rng(42).choice(vec,(50000,24)).mean(1),[2.5,97.5])
  assert lo>=-10 and hi<=13
  a.hlines(i,lo,hi,color=ink,lw=1.4);a.scatter(vec.mean(),i,color=red,s=21,zorder=3)
  a.text(1.04,i,txt(f'{vec.mean():+.3f}'),ha='left',va='center',transform=a.get_yaxis_transform())
 a.axvline(0,c=mid,ls=':');a.set(xlim=(-10,13),xticks=[-10,-5,0,5,10],ylim=(-.5,3.5),xlabel='Difference from history (pp)')
 a.set_title(['A   All pairs','B   Break ties only'][j],loc='left')
 a.text(1.04,1.06,'Mean',weight='bold',transform=a.transAxes);guide(a)
axes[0].set_yticks(range(4),['Linear','Flash','Astra','Opus'])
leg(fig,[mark('o',red),Line2D([],[],color=ink)],['Mean difference','95% repository bootstrap interval'],1.02)
finish(fig,'routes')

