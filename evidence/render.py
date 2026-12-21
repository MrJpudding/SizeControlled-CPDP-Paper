from audit import *
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for weight in ['normal','bold']:
 font_manager.findfont(font_manager.FontProperties(family='Times New Roman',weight=weight),fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
D=Path('../generated');D.mkdir(exist_ok=True)
def table(key,caption,header,rows,note=''):
 n=len(header.split('&'))
 lines=[r'\begin{table*}[!t]\centering\caption{'+caption+r'}\label{t:'+key+r'}\footnotesize',
 r'\begin{tabular}{l'+'r'*(n-1)+r'}\toprule',header+r'\\\midrule']
 for row in rows:
  assert len(row)==n
  lines.append(' & '.join(str(x) if isinstance(x,str) else f'{x:.4f}' for x in row)+r'\\')
 lines+=[r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{.93\textwidth}\footnotesize '+note+r'\end{minipage}\end{table*}']
 (D/(key+'.tex')).write_text('\n'.join(lines))
def auc(a,b):return mannwhitneyu(a,b).statistic/(len(a)*len(b))
def name(x):return re.sub('_20[0-9]{2}$','',x.removeprefix('HDP_')).replace('_',' ').replace('FedCPDP','FedCPDP proxy').replace('TSEL','TSEL proxy')
def interval(y):return ('[%.4f, %.4f]'%tuple(ci(y))).replace('-0.0000','0.0000')
M=np.load('modules.npz')
rows=[];rng=np.random.default_rng(42);nr=1000;mov=0
for (fam,pr),g in t.groupby(['family','project']):
 key=fam+'/'+pr
 pos=g.pos_row_idx.to_numpy();neg=g.neg_row_idx.to_numpy()
 y=M[key+'/y'].flatten()
 assert (y[pos]==1).all() and (y[neg]==0).all()
 perm=np.tile(np.arange(len(g)),(nr,1))
 for ix in g.reset_index(drop=True).query('loc_pos==loc_neg').groupby('loc_pos').groups.values():
  ix=np.array(ix)
  if len(ix)>1:
   mov+=len(ix);perm[:,ix]=rng.permuted(perm[:,ix],axis=1)
 for m in ['ManualDown_Size','TargetOnly_MeanRank','HDP_Random_LR']:
  sc=M[key+'/'+m].flatten()
  x=sc[pos];b1=sc[neg]
  win=lambda u:.5+.5*np.sign(x-u)
  assert abs(win(b1).mean()-z.loc[(m,key),'auc_paired'])<1e-10,(key,m,win(b1).mean(),z.loc[(m,key),'auc_paired'])
  rows.append([key,pm[key],m,auc(sc[y==1],sc[y==0]),auc(x,b1),win(b1).mean(),*win(b1[perm]).mean(1)])
g=pd.DataFrame(rows,columns=['target','parent','model','A','B','C',*range(nr)])
g.to_csv('decomposition.csv',index=False)
e=g.drop(columns='target').groupby(['model','parent']).mean()
L=[];print('movable',mov)
leg=read(next(out.glob('legacy_28*.csv'))).sort_values('mean_39',ascending=False)
table('legacy','Matched concordance across 39 parents. Entries with zero edges use target data only.',r'Entry & Edges & Mean & Lower & Upper',[[name(x.method),str(x.n_edges_used),x.mean_39,x.ci_lo_39,x.ci_hi_39] for x in leg.itertuples()],r'Intervals are marginal 95\% parent bootstrap intervals. The parent mean averages releases within each parent before averaging parents.')
post=read(next(out.glob('post2018*.csv'))).merge(q,left_on='method',right_on='model')
table('post','Twelve additional implementations. Descriptive scores by release and inference by parent.',r'Entry & Full & Thirds & Tenths & Paired & $\Delta_{39}$ & $p_W$ & BH & Holm & Exact Holm',[[name(x.method),x.full_75,x.tertile_75,x.decile_75,x.paired_75,x.delta39,x.p_asym,x.BH_asym,x.holm,x.holm_exact] for x in post.itertuples()],r'The first four scores weight 75 datasets equally. Differences subtract Random LR within the same 39 parents. Exact Holm uses the conditional distribution of the signed ranks.')

def stats(x,y):
 d=((x-y)*2).groupby(w.repo).sum().astype(int)
 return [d.mean()/20,interval(d/20),pval(d),flip(d)]
base=w['hist']
entries={'History':base,'UniXcoder linear':w.linear_base,'Linear +R+P':w.linear_rp,'MLP':w.mlp_base,'MLP +R+P':w.mlp_rp,'Flash':w.judge,'Flash + history':w.fusion}
for model in ['astra','claude']:
 h=read(f'inputs/phase3/pair_scores_pooled24_{model}.csv').set_index('pair_id').loc[w.index]
 lab='Astra' if model=='astra' else 'Opus'
 entries[lab]=h.win
 entries[lab+' + history']=h.fusion_win
for p in sorted((r/'06_phase4_modern_lora_outputs/per_model').glob('*pooled24*.csv')):
 lab=('Jina' if 'jina' in p.name else 'Qwen 1.5B')+' LoRA'+(' +P' if 'rp.' in p.name else '')
 entries[lab]=read(p).set_index('pair_id').loc[w.index].win
L=[]
for k,x in entries.items():
 a2=x.iloc[:80];d2=((a2-.5)*2).groupby(w.repo).sum().astype(int)
 L.append([k,a2.mean(),flip(d2),x.iloc[80:].mean(),x.mean(),interval(x.groupby(w.repo).mean()),x[w.buggy_is_shorter].mean(),x[~w.buggy_is_shorter].mean(),stats(x,.5)[2]])
table('external','External accuracy by cohort and direction. Each repository contributes ten pairs.',r'Score & First & $p_F$ & Second & Pooled & 95\% CI & Short & Long & $p_W$',L,r'First and second refer to 8 and 16 repositories. Short and long refer to the fix-side file. Tests against .50 use exact mean flips for the first cohort and nominal signed ranks for the pooled cohort. A printed 0.0000 denotes a value below .00005.')
L=[]
for label,keys,ref in [('vs. Flash',list(entries)[7:11],w.judge),('vs. Flash + history',list(entries)[8:11:2],w.fusion),('vs. history',list(entries)[7:11],base),('vs. chance',list(entries)[7:11],.5),('vs. chance',list(entries)[11:],.5),('vs. history',list(entries)[11:],base)]:
 rows=[stats(entries[k],ref) for k in keys];pvals=[x[2] for x in rows]
 for k,row,bh,hol in zip(keys,rows,st.false_discovery_control(pvals),adj(pvals)):
  L.append([k,label,*row,bh,hol])
table('families','Paired model comparisons on 24 repositories. Each consecutive block of four (two for matched fusion) forms a separate exploratory family.',r'Model & Reference & Difference & 95\% CI & $p_W$ & $p_F$ & BH & Holm',L,r'BH and Holm adjust the signed-rank tests. The exact flip statistic is the absolute sum of repository differences. Values below .00005 display as 0.0000.')
table('frozen','Primary frozen heads. Separate 20-test families compare each head with chance and history.',r'Backbone & Head & Second & Pooled & $p_{.5}$ & BH & Holm & $p_{H}$ & BH & Holm',[[x.model.replace('_',' '),x.head[8:].replace('_',' '),x.h2,x.p24,x.vs50,x.vs50BH,x.vs50Holm,x.vsHist,x.vsHistBH,x.vsHistHolm] for x in df.itertuples()])
table('route','Exploratory replay. Only the 39 ties in history invoke a second score.',r'Second score & First & Second & Pooled & Gain & 95\% CI & $p_F$ & Holm & $+ / 0 / -$',[[dict(judge='Flash',astra='Astra',claude='Opus',linear_base='Linear',linear_rp='Linear +R+P',mlp_base='MLP',mlp_rp='MLP +R+P').get(x.route,x.route.replace('_',' ')),x.H1,x.H2,x.p24,x.delta,interval(((routes[x.route]-base).groupby(w.repo).mean())),x.p_flip,x.within_comparator_Holm_flip,f'{x.pos}/{x.tie}/{x.neg}'] for x in rt.itertuples() if x.vs=='history'],r'Gain is relative to history across all 240 pairs. Holm adjusts seven exact flip tests in this retrospective analysis. Counts refer to repositories.')
fig,axes=plt.subplots(1,2,figsize=(7,3),sharey=True)
for i,k in enumerate(['UniXcoder linear','Flash','Astra','Opus']):
 for j,x in enumerate([entries[k] if i==0 else entries[k+' + history'],routes[['linear_base','judge','astra','claude'][i]]]):
  d=(x-base).groupby(w.repo).mean()*100
  lo,hi=ci(d);ax=axes[j];ax.hlines(i,lo,hi,color='#595959',lw=2);ax.scatter(d.mean(),i,c='#AE1937',zorder=3);ax.text(d.mean(),i+.16,f'{d.mean():+.2f}',ha='center',fontsize=8)
for ax,title in zip(axes,['All pairs','History ties only']):
 ax.set_title(title,fontsize=10);ax.axvline(0,ls=':',c='gray');ax.set_xlim(-10,13);ax.set_xlabel('Gain over history (pp)');ax.set_ylim(-.5,3.55)
axes[0].set_yticks(range(4),['Linear','Flash','Astra','Opus']);fig.tight_layout();fig.savefig(D/'routes.pdf')

