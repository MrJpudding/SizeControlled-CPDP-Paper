from pathlib import Path
import numpy as np,pandas as pd,scipy.stats as st
def run(t,v,w,pm,entries,table):
 M=np.load('modules.npz')
 rows=[]
 for (fam,pr),g in t.groupby(['family','project']):
  key=fam+'/'+pr
  loc,y,lr,tr=[M[key+'/'+m].ravel() for m in ['ManualDown_Size','y','HDP_Random_LR','TargetOnly_MeanRank']]
  pos=np.where((y==1)&(loc>0))[0];neg=np.where((y==0)&(loc>0))[0]
  neg=neg[loc[neg].argsort()];q=loc[neg]
  l=np.searchsorted(q*11,loc[pos]*10);h=np.searchsorted(q*10,loc[pos]*11,'right')
  a=pos[l<h];b=neg[np.cumsum(np.bincount(l,minlength=len(q)+1)-np.bincount(h,minlength=len(q)+1))[:-1]>0]
  assert set(g.pos_row_idx)<=set(a) and set(g.neg_row_idx)<=set(b)
  def E(m):return st.mannwhitneyu(m[a],m[b],method='asymptotic').statistic/(len(a)*len(b))
  def pred(m):return np.sign(m[g.pos_row_idx]-m[g.neg_row_idx])
  rows.append([key,pm[key],len(a),len(b),sum(h-l),E(loc),E(tr),E(lr),st.spearmanr(lr,tr).statistic,sum(pred(lr)!=pred(tr))])
 e=pd.DataFrame(rows,columns='target parent positive negative edges size target_rank LR rho disagreements'.split())
 e.to_csv('eligibility.csv',index=False)
 assert tuple(e[['positive','negative','edges','disagreements']].sum())==(17332,103499,5981695,708)
 a=pd.read_csv('decomposition.csv',usecols=['target','parent','model','A','B','C'])
 def ci(y):
  z=np.asarray(y)
  return np.quantile(np.random.default_rng(42).choice(z,(50000,len(z))).mean(1),[.025,.975])
 L=[]
 for model,col,title in [('ManualDown_Size','size','Size'),('TargetOnly_MeanRank','target_rank','Target rank'),('HDP_Random_LR','LR','Random LR')]:
  u=a[a.model==model].merge(e[['target',col]],on='target').groupby('parent')[['A',col,'B','C']].mean()
  dif=np.diff(u.values,axis=1)
  L.append([title,*u.mean(),*['[%+.3f, %+.3f]'%tuple(100*ci(d)) for d in dif.T]])
 print(L)
 assert len(u)==39 and np.allclose(np.diff(u.mean().to_numpy()),dif.mean(axis=0),atol=1e-12)
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 df_fig=pd.DataFrame({'EA':dif[:,0]*100,'BE':dif[:,1]*100,'CB':dif[:,2]*100},index=u.index)
 df_fig=df_fig.assign(_p=df_fig.index).sort_values(['BE','_p'],kind='mergesort').drop(columns='_p')
 assert np.allclose(df_fig[['EA','BE','CB']].mean().to_numpy(),dif.mean(axis=0)*100,atol=1e-12)
 labels=['Apache Lucene' if p=='apache_lucene' else p for p in df_fig.index]
 spans=[(-36,6),(-70,6),(-20,28)]
 ratios=[hi-lo for lo,hi in spans]
 fig,axs=plt.subplots(1,3,figsize=(7.08,6.10),sharey=True,gridspec_kw={'width_ratios':ratios,'wspace':0.09})
 fig.subplots_adjust(left=0.190,right=0.988,top=0.878,bottom=0.092)
 y_pos=np.arange(len(df_fig))
 specs=[('EA','A  Eligibility (E \u2212 A)',[-30,-20,-10,0]),('BE','B  Retained sample (B \u2212 E)',[-60,-40,-20,0]),('CB','C  Pairing (C \u2212 B)',[-20,-10,0,10,20])]
 neg_col='#A9233B';neg_stem='#C64B58';pos_col='#353535';mean_col='#C86408';minus='\u2212'
 for ax,(col,title,ticks),(lo,hi) in zip(axs,specs,spans):
  vals=df_fig[col].to_numpy()
  mval=float(vals.mean())
  for i in range(0,len(df_fig),2):
   ax.axhspan(i-0.5,i+0.5,color='#F4F4F4',lw=0,zorder=0)
  ax.grid(axis='x',color='#E4E4E4',lw=0.55,zorder=1)
  ax.axvline(0,color='#252525',lw=0.85,zorder=2)
  ax.axvline(mval,color=mean_col,ls='--',lw=1.15,zorder=5)
  for i,val in enumerate(vals):
   if abs(val)<1e-12:
    ax.scatter(0,i,s=18,facecolor='white',edgecolor=pos_col,lw=0.9,zorder=4)
   else:
    sc=neg_stem if val<0 else pos_col
    mc=neg_col if val<0 else pos_col
    ax.hlines(i,0,val,color=sc,lw=1.1,zorder=3)
    ax.scatter(val,i,s=17,color=mc,edgecolors='none',zorder=4)
  ax.set_xlim(lo,hi)
  ax.set_xticks(ticks)
  ax.set_xticklabels([f'+{t}' if t>0 else ('0' if t==0 else f'{minus}{abs(t)}') for t in ticks],fontsize=8.2)
  ax.tick_params(axis='x',length=2.5,pad=2.5)
  ax.tick_params(axis='y',length=0,pad=4)
  ax.set_title(title,loc='left',fontsize=9.2,fontweight='bold',pad=16)
  sgn='+' if mval>0 else (minus if mval<0 else '')
  mtxt=f'Mean: {sgn}{abs(mval):.2f} pp'
  ax.text(0.0,1.012,mtxt,transform=ax.transAxes,ha='left',va='bottom',fontsize=8.2,color=mean_col,fontweight='bold')
 axs[0].set_yticks(y_pos)
 axs[0].set_yticklabels(labels,fontsize=8.0)
 axs[0].set_ylim(len(df_fig)-0.45,-0.55)
 axs[0].set_ylabel('39 parent projects (sorted by B \u2212 E)',fontsize=8.8,labelpad=4)
 fig.supxlabel('Successive change in Random LR concordance, equal-release parent means (percentage points; shared scale)',fontsize=8.8,x=0.589,y=0.020)
 handles=[
  Line2D([0],[0],marker='o',color=neg_stem,markerfacecolor=neg_col,markeredgecolor='none',lw=1.1,ms=4.5,label='Decrease (< 0)'),
  Line2D([0],[0],marker='o',color=pos_col,markerfacecolor=pos_col,markeredgecolor='none',lw=1.1,ms=4.5,label='Increase (> 0)'),
  Line2D([0],[0],marker='o',color='none',markerfacecolor='white',markeredgecolor=pos_col,markeredgewidth=0.9,ms=4.5,label='No change (0)'),
  Line2D([0],[0],color=mean_col,ls='--',lw=1.15,label='39-parent mean'),
 ]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(0.589,0.992),ncol=4,frameon=False,fontsize=8.2,handlelength=1.6,columnspacing=1.2)
 fig.savefig('../generated/stages.pdf',metadata={'CreationDate':None});plt.close(fig)
 table('stages','Concordance across 39 parents and intervals for successive changes.',r'Score & A & E & B & C & E $-$ A & B $-$ E & C $-$ B',L,r'The first four columns show parent means. The last three give paired 95\% bootstrap intervals in percentage points. A uses all modules, E uses eligible modules, B uses retained modules and C uses only the assigned pairs.')
 n=t.groupby((t.family+'/'+t.project).map(pm)).size()
 L=[];out=[]
 for cutoff in [1,5,10,25]:
  x=v.loc[n>=cutoff];d={k:ci(x[k]) for k in x}
  for k in x:out.append([cutoff,len(x),k,x[k].mean(),*d[k]])
  lo,hi=d['HDP_Random_LR']
  L.append([str(cutoff),str(len(x)),f'{n[n>=cutoff].sum():,}',x.HDP_Random_LR.mean(),f'[{lo:.4f}, {hi:.4f}]',str(sum(l>.50 for l,h in d.values()))])
 pd.DataFrame(out,columns='minimum parents method mean lo hi'.split()).to_csv('small_parents.csv',index=False)
 table('support','Sensitivity to the number of matched pairs per parent.',r'Minimum & Parents & Pairs & Random LR & 95\% CI & Above .50',L,r'The final column counts entries whose marginal 95\% parent bootstrap interval lies wholly above .50. These are descriptive counts without a simultaneous coverage guarantee. Each restriction changes the population.')
 D=pd.read_csv('redraw.csv').set_index(['model','parent'])
 diff=D.loc['HDP_Random_LR']-D.loc['TargetOnly_MeanRank']
 (diff.sum()-diff<0).sum(axis=1).rename('trailing_draws').to_csv('leave_one.csv')
 out=[]
 for f in sorted(Path('inputs/phase2').glob('*holdout*csv')):
  x=pd.read_csv(f);r=np.tile(x.repo,2);s=np.log(np.r_[x.sloc_buggy,x.sloc_clean])
  def center(u):return u-pd.Series(u).groupby(r).transform('mean').values
  for head in ['linear','mlp']:
   for recipe in ['base','rp']:
    k='primary_'+head+'_'+recipe
    b,c=x[k+'_sb'],x[k+'_sc'];y=np.r_[b,c]
    out.append([f.stem,head,recipe,np.corrcoef(s,y)[0,1],np.corrcoef(center(s),center(y))[0,1],np.corrcoef(np.log(x.sloc_buggy/x.sloc_clean),b-c)[0,1]])
 pd.DataFrame(out,columns='sample head recipe pooled_r centered_r paired_r'.split()).to_csv('signed_correlations.csv',index=False)
 gap=(w.cb-w.cc).abs()
 pd.DataFrame([[i,sum(gap>=i),*[(entries[j+' + history']-w['hist'])[gap>=i].sum() for j in ['Flash','Astra','Opus']]] for i in [4,6,8]],columns='min_gap n Flash Astra Opus'.split()).to_csv('cutoffs.csv',index=False)

