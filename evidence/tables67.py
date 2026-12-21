import pandas as pd
from pathlib import Path
def read(name):return pd.read_csv(name+'67.csv',float_precision='round_trip')
def table(label,title,fmt,header,rows,note):
 lines=[r'\begin{table*}[!t]\centering\footnotesize',r'\caption{'+title+r'}\label{t:'+label+r'67}',r'\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}'+fmt+r'@{}}\toprule',header+r'\\\midrule',*rows,r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{.94\textwidth}\footnotesize '+note+r'\end{minipage}',r'\end{table*}']
 Path('../generated/'+label+'67.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
def ci(a,b,c):return r'$%+.2f\;[%+.2f,%+.2f]$'%(100*a,100*b,100*c)
def acc(a,b,c):return r'$%.4f\;[%.4f,%.4f]$'%(a,b,c)
d=read('adjusted').set_index('method')
rows=[]
for k,name in [('HDP_Random_LR','Random LR'),('TargetOnly_MeanRank','Target rank'),('gap','Paired gap (pp)')]:
 x=d.loc[k];fmt=ci if k=='gap' else acc
 rows.append(' & '.join([name,fmt(x.edge,x.el,x.eh),fmt(x.case,x.cl,x.ch),ci(x.delta,x.dl,x.dh)])+r'\\')
table('placement','Exact-length comparisons with two choices of weights. All columns use the same 12,698 supported positives from 74 releases and 38 parents.','lrrr','Rule & Equal comparisons & Equal positives & Change (pp)',rows,r'Equal comparisons weights each of the 906,833 pairs equally within its release. Equal positives first averages the comparisons for each positive. The gap subtracts target rank from Random LR. The change subtracts the first weighting from the second. Intervals resample parents jointly.')
d=read('window').set_index(['cohort','rule'])
rows=[]
for k,name in [('annual','Days 0--364'),('recent','Days 0--179'),('older','Days 180--364'),('unmarked','Year, no keyword')]:
 x=d.loc['All',k]
 rows.append(r'%s & %.4f & %.4f & %.4f & %d & %s & %s\\'%(name,d.loc[('H1',k),'pair_mean'],d.loc[('H2',k),'pair_mean'],x.pair_mean,x.ties,ci(x.delta,x.low,x.high),ci(x.route,x.rl,x.rh)))
table('time','Age of path activity and ranking accuracy. The two difference columns evaluate distinct decisions on all 240 pairs.','lrrrrrr','Count & H1 & H2 & Pooled & Ties & Replace annual (pp) & Break history ties (pp)',rows,r'H1 and H2 contain 80 and 160 pairs. Ties counts equal path counts. Replacement compares each literal-path rule with the annual literal-path rule. Tie breaking changes only the 39 ties of the archived rename-following rule. Intervals resample the 24 repositories. Ages are measured in complete days at the parent commit.')
d=read('fallback')
x=read('strata')
rows=[]
for k,name in [('HDP_KS_Nam','KS Nam'),('HDP_CTKCCA_Fixed','CTKCCA Fixed'),('HDP_FD_HDP_2026','FD-HDP'),('rest','Other 21 rules')]:
 sel=('HDP_KS_Nam','HDP_CTKCCA_Fixed','HDP_FD_HDP_2026')
 z=x[x.method==k] if k!='rest' else x[~x.method.isin(sel)]
 a=z[z.status=='reported'];b=z[z.status=='unflagged']
 u=d[(d.rule=='informative')&((d.method==k) if k!='rest' else ~d.method.isin(sel))]
 assert u.targets.nunique()==1 and u.parents.nunique()==1
 row=u.iloc[0]
 rows.append(r'%s & %s & %s & %s & %s & %s & %s\\'%(name,f'{a.edges.sum():,}',f'{b.edges.sum():,}',a.tied.sum(),b.tied.sum(),f'{row.targets}/{row.parents}',ci(row.delta,row.low,row.high) if row.excluded else 'No removals'))
table('status','Recorded fallbacks and ties on the matched sample. Each transfer implementation returned scores for all 2,916 directed edges.','lrrrrrr',r'Rule & Flagged & Unflagged & All ties (flagged) & All ties (unflagged) & Releases/parents & Change (pp)',rows,r'All ties counts edges tying every matched pair. The last column removes the union of flagged and all-tie edges, holding supported releases fixed. A flag records a fallback. An unflagged return can include an undocumented substitution. Counts in the last row sum across 21 implementations. Support is per implementation.')
cells=read('heads')
c=read('contrasts')
rows=[]
for model,name in [('codet5p_110m_emb','CodeT5+'),('jina_code_v2','Jina'),('qwen25_coder_1_5b','Qwen 1.5B'),('qwen25_coder_3b','Qwen 3B'),('starcoder2_3b','StarCoder2')]:
 for head in ['linear','mlp']:
  t=cells[(cells.model==model)&(cells['head']==head)&(cells.cohort=='All')].set_index('rule')
  v=c[(c.model==model)&(c['head']==head)&(c.reference=='tokens')].iloc[0]
  rows.append(r'%s & %s & %.4f & %.4f & %.4f & %.4f & %s & %.4f & %.4f & $%+.2f/%+.2f$\\'%(name,'Linear' if head=='linear' else 'MLP',*[t.loc[k,'accuracy'] for k in ('base','sloc','tokens','cap')],ci(v.delta,v.low,v.high),v.holm10,v.holm30,t.loc['tokens','r_sloc'],t.loc['cap','r_sloc']))
table('cap','Length covariates in frozen-encoder training. Each row uses the same embeddings, five seeds and 240 external pairs.','llrrrrrrrr',r'Encoder & Head & Base & SLOC & Tokens & Capped & Capped minus tokens (pp) & Holm 10 & Holm 30 & $r_T/r_C$',rows,r'Base omits both length interventions. The next three columns use residualization and a score penalty with log source lines, log token count, or log token count capped before taking logs. Intervals resample 24 repositories. Holm values adjust two-sided exact sign flips over ten capped-versus-token contrasts or all 30 capped contrasts. The last column shows signed correlations with log SLOC after centering both variables within repositories, for total and capped token training respectively.')

