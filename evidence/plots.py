"""Reconstruct the manuscript exhibits. Run from evidence/."""
from extend import *
import matplotlib as mpl
from matplotlib.patches import Rectangle
navy='#252525';teal='#393939';gold='#A5233B';grey='#E7E7E7';txt='#111111'
mpl.rcParams.update({'axes.edgecolor':'#737373','axes.labelcolor':txt,'text.color':txt,'xtick.color':txt,'ytick.color':txt,'axes.titleweight':'bold','axes.titlesize':10,'axes.labelsize':9,'font.size':8.5})
def finish(fig,key):
 fig.savefig(D/f'{key}.pdf',metadata={'CreationDate':None});plt.close(fig)
def panel(ax,title):
 ax.set_title(title,loc='left',pad=9)
def marker(ax):
 ax.grid(axis='x',color=grey,lw=.6);ax.set_axisbelow(True);ax.tick_params(length=2)
fig,axs=plt.subplots(1,3,figsize=(7.02,2.64))
fig.subplots_adjust(left=.077,right=.975,top=.82,bottom=.22,wspace=.42)
P=np.array([100,200,300,400,810,900]);N=np.array([20,40,98,202,295,402])
for j,ax in enumerate(axs):
 mask=np.ones((6,6),bool)
 if j:mask[4:,:]=False;mask[:,:2]=False
 if j==2:mask=np.eye(6,k=2,dtype=bool)
 for b0,c0 in np.ndindex(6,6):
  win=P[b0]>N[c0];take=mask[b0,c0]
  ax.add_patch(Rectangle((c0-.5,b0-.5),1,1,fc=('#363636' if win else '#F1DCE0') if take else '#EFEFEF',ec='white',lw=1.3))
  if take:ax.text(c0,b0,'1' if win else '0',ha='center',va='center',color='white' if win else '#29231D',fontsize=8)
 if j<2:ax.add_patch(Rectangle((1.5,-.5),4,4,ec='#A5233B',lw=1.4,fill=False,clip_on=False))
 ax.set(xticks=range(6),xticklabels=N,yticks=range(6),yticklabels=P,xlim=(-.5,5.5),ylim=(5.5,-.5))
 ax.tick_params(length=0,labelsize=7,pad=3)
 for sp in ax.spines.values():sp.set_visible(False)
 panel(ax,['A   Full release','B   Retained files','C   Matched pairs'][j])
 ax.set_xlabel(['28 / 36    =    0.778','8 / 16    =    0.500','2 / 4    =    0.500'][j],labelpad=6)
axs[0].set_ylabel('Positive file size')
finish(fig,'example')

fig,axs=plt.subplots(1,2,figsize=(7.05,2.6),layout='constrained')
for j,ax in enumerate(axs):
 diffs=[]
 for k,(m,lab,col) in enumerate(zip(models[1:],['Target rank','Random LR'],['#BE3346',navy])):
  d=e.loc[m].iloc[:,3:].mean() if not j else redraw.loc[m].mean()
  diffs.append(d.values)
  ax.hist(d*100,bins=np.arange(51,56.5,.16),alpha=.22,color=col)
  ax.hist(d*100,bins=np.arange(51,56.5,.16),histtype='step',lw=1.3,color=col,label=lab)
  ax.axvline(e.loc[m].C.mean()*100,color=col,ls=':',lw=1.2)
 print('reversals',j,np.sum(diffs[0]>diffs[1]),'draws tied',sum(diffs[0]==diffs[1]),np.quantile(diffs[1]-diffs[0],[.025,.975]))
 panel(ax,['A   Change exact partners','B   Resample file identities'][j])
 ax.set(xlim=(51,56.45),xticks=[52,53,54,55],xlabel='Matched concordance (%)')
 ax.set_ylabel('Draws');ax.legend(loc='upper right',frameon=False,fontsize=7)
finish(fig,'selection')
fig,ax=plt.subplots(figsize=(3.45,3.25),layout='constrained')
ps=post.sort_values('full_75',ascending=True).reset_index(drop=True)
for i,x in ps.iterrows():
 ax.plot([x.full_75,x.paired_75],[i,i],color='#ADADAD',zorder=1)
 ax.scatter(x.full_75,i,marker='o',edgecolor=navy,facecolor='white',s=25,label='Full' if i==0 else '',zorder=3)
 ax.scatter(x.paired_75,i,marker='D',c=gold,s=17,label='Paired' if i==0 else '',zorder=3)
ax.set_yticks(range(len(ps)),[name(x) for x in ps.method]);ax.axvline(.5,color='#777777',ls=':',lw=1)
ax.set_xlabel('Release-weighted concordance');marker(ax)
ax.legend(ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(0,1.13))
finish(fig,'legacy_shift')
fig,axs=plt.subplots(1,2,figsize=(7.05,2.86),layout='constrained')
for ax,keys,label in [(axs[0],['History','UniXcoder linear','Linear +R+P','MLP','MLP +R+P','Flash','Flash + history'],'A   Baseline systems'),(axs[1],['Jina LoRA','Jina LoRA +P','Qwen 1.5B LoRA','Qwen 1.5B LoRA +P','Astra','Opus','Astra + history','Opus + history'],'B   Exploratory systems')]:
 for i,k in enumerate(keys):
  x=entries[k];short=x[w.buggy_is_shorter].mean();long=x[~w.buggy_is_shorter].mean()
  ax.hlines(i,short,long,color='#ADADAD',lw=1.5);ax.scatter(short,i,c=teal,s=24,zorder=3);ax.scatter(long,i,marker='^',edgecolor=gold,facecolor='none',lw=1.2,s=37,zorder=4)
 ax.set_yticks(range(len(keys)),keys);ax.set(xlim=(.43,.73),ylim=(len(keys)-.5,-.5),xlabel='Pair accuracy',xticks=np.arange(.45,.71,.05));marker(ax);panel(ax,label)
 ax.axvline(.5,color='gray',ls=':')
finish(fig,'directions')
fig,axs=plt.subplots(1,2,figsize=(7.05,3.0),layout='constrained')
names={'codet5p_110m_emb':'CodeT5+','jina_code_v2':'Jina','qwen25_coder_1_5b':'Qwen 1.5B','qwen25_coder_3b':'Qwen 3B','starcoder2_3b':'StarCoder2'}
for j,head in enumerate(['linear','mlp']):
 ax=axs[j]
 for i,(key,lab) in enumerate(names.items()):
  k=read(f'inputs/phase2/pair_scores_holdout2_{key}.csv')
  l=np.log(np.r_[k.sloc_buggy,k.sloc_clean])
  vals=[np.corrcoef(l,np.r_[k[p+'_sb'],k[p+'_sc']])[0,1]**2 for p in [f'primary_{head}_base',f'primary_{head}_rp']]
  print(key,head,vals)
  ax.plot(vals,[i,i],c='#ADADAD',lw=1.7,zorder=1)
  ax.scatter(vals[0],i,marker='o',edgecolor=navy,facecolor='white',zorder=3,s=30,label='Base' if i==0 else '')
  ax.scatter(vals[1],i,c=gold,s=18,marker='D',zorder=4,label='+R+P' if i==0 else '')
 ax.set_yticks(range(5),names.values());panel(ax,['A   Linear head','B   MLP head'][j]);ax.set(xlim=(-.009,.24),ylim=(4.48,-.65),xlabel='Squared score–length correlation');marker(ax)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=7.8)
finish(fig,'probe_shift')
L=[]
fig,axs=plt.subplots(1,2,figsize=(7,2.75),sharey=True,layout='constrained')
for ax,key,title in zip(axs,['jina_code_v2','qwen25_coder_1_5b'],['Jina','Qwen 1.5B']):
 y0=pd.concat([read(f'inputs/phase2/pair_scores_holdout{i}_{key}.csv') for i in [1,2]]).set_index('pair_id').loc[w.index]
 scores=[y0.primary_linear_base,y0.primary_mlp_rp,entries[title+' LoRA'],entries[title+' LoRA +P']]
 for i,x in enumerate(scores):
  low,high=ci(x.groupby(w.repo).mean());col=navy if i<2 else gold
  ax.hlines(i,low,high,color=col,lw=1.9);ax.scatter(x.mean(),i,c=col,s=24);ax.text(x.mean(),i-.17,f'{x.mean():.3f}',ha='center',color=col,zorder=5,bbox=dict(facecolor='white',edgecolor='none',pad=.4))
 for i,j in [(2,0),(3,0),(3,2)]:
  L.append([title,['Base vs. frozen linear','+P vs. frozen linear','+P vs. Base'][0 if i==2 else (1 if j==0 else 2)],*stats(scores[i],scores[j])])
 ax.set(xlim=(.4,.67),ylim=(3.5,-.7),xlabel='Pooled accuracy');marker(ax);panel(ax,title)
 ax.axvline(.5,color='gray',ls=':');ax.axvline(base.mean(),color='#676767',ls='--')
axs[0].set_yticks(range(4),['Frozen linear','Frozen MLP +R+P','LoRA base','LoRA +P'])
finish(fig,'adapters')
table('adapter_delta','Within-backbone contrasts on 240 external pairs. Positive values favor the first protocol.',r'Encoder & Comparison & Difference & 95\% CI & $p_W$ & $p_F$',L,r'Base and +P refer to the adapter runs. Comparisons with the frozen head change training sets, token limits and aggregation. Tests are exploratory and unadjusted.')



# Final table formatting
p=D/'moves.tex'
p.write_text(p.read_text().replace('Judge & L',r' & \multicolumn{3}{c}{History loss (66)} & \multicolumn{3}{c}{History tie (39)} & \multicolumn{3}{c}{History win (135)} & \multicolumn{3}{c}{Net wins}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}Judge & L'))
p=D/'legacy.tex'
z=p.read_text().splitlines()
lines=[z[0].replace('Entries with zero','Read down each column. Entries with zero'),r'\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}lrrrr@{\qquad}lrrrr@{}}\toprule',z[2].split('\\')[0]+' & '+z[2]]
for i in range(3,17):lines.append(z[i][:-2]+' & '+z[i+14])
p.write_text('\n'.join(lines+z[-2:]))
p=D/'frozen.tex'
s=p.read_text().replace(' & Second &',' & H2 &').replace('linear base','Linear').replace('mlp base','MLP').replace('linear rp','Linear +R+P').replace('mlp rp','MLP +R+P')
for key,lab in names.items():s=s.replace(key.replace('_',' '),lab)
p.write_text(s.replace(r'\footnotesize \end{minipage}',r'\footnotesize H2 denotes Holdout-2. Each block gives the base and penalized heads. The raw two-sided signed-rank tests use all 24 repositories. Each adjusted column refers to the nearest raw test to its left.\end{minipage}'))
p=D/'families.tex'
s=p.read_text().splitlines()
for i in (21,17,13,9,7):s.insert(i,r'\midrule')
p.write_text('\n'.join(s).replace('0.0000 & 0.0003',r'$<.0001$ & 0.0003').replace(' Values below .00005 display as 0.0000.',''))

p=D/'external.tex'
p.write_text(p.read_text().replace(' A printed 0.0000 denotes a value below .00005.', ''))
rows=[]
for k,lab in [('retained','Neither'),('positive','Positive'),('negative','Negative'),('both','Both')]:
 x=control.loc[k]
 rows.append([lab,*(f'{v:+.2f}' for v in np.quantile(x,[.025,.5,.975])*100),str(sum(x<0))])
table('identity','Which substitutions reverse the ranking?',r'Open class & 2.5\% & Median & 97.5\% & Reversals',rows,r'Random LR minus target rank in percentage points. Within each class, release and length, we permute retained files or sample from all files if the class is open. Reversals count negative differences in 1,000 draws.')
p=D/'identity.tex'
p.write_text(p.read_text().replace('table*','table').replace(r'.93\textwidth',r'\linewidth'))
from comparisons import analyse
import audit as orig
analyse(orig.v,orig.z,orig.t,orig.w,entries,table,name,finish)

from review22 import run
run(orig.t,orig.v,orig.w,orig.pm,entries,table)
