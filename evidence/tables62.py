"""Run after plots.py, inference62.py and extend.py."""
from pathlib import Path
import pandas as pd,numpy as np,re
from decimal import Decimal,ROUND_HALF_UP
def fmt(x):return format(Decimal(str(x)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP),'+.2f')
def read(k):return pd.read_csv(k+'62.csv',float_precision='round_trip')
r=read('contrasts').set_index(['method','reference'])
l=read('legacy').set_index(['method','reference'])
s=read('stages').set_index(['method','contrast'])
f=read('families').set_index(['family','test','method','reference'])
D=Path('../generated')
def pv(x):return '$<.0001$' if x<.00005 else f'{x:.4f}'
def inject(name,pairs,idx,header,source=r):
 p=D/(name+'.tex')
 lines=p.read_text('utf8').splitlines()
 marker=r'$p_R$'
 if marker in lines[2]:return
 lines[1]=r'\setlength{\tabcolsep}{3.2pt}'+lines[1].replace(r'}\toprule','r'*len(header)+r'}\toprule')
 lines[2]=lines[2].replace(r'\\\midrule',' & '+' & '.join(header)+r'\\\midrule')
 i=0
 for j,row in enumerate(lines[3:],3):
  if ' & ' not in row or not row.endswith(r'\\'):continue
  cells=row[:-2].split(' & ')
  values=[]
  for m,ref in pairs[i]:
   a=source.loc[(m,ref)]
   if idx is not None:
    col=idx[len(values)]
    assert abs(float(cells[col])-a['asym'])<=.00005001,(m,ref,cells[col],a['asym'])
   values.append(pv(a['rank']))
  lines[j]=row[:-2]+' & '+' & '.join(values)+r'\\'
  i+=1
 assert i==len(pairs)
 lines[-1]=lines[-1].replace(r'\end{minipage}',r' $p_R$ gives the unadjusted exact signed-rank probability.'+(' BH and Holm refer to the normal approximation.' if name in ['families','frozen'] else '')+r'\end{minipage}')
 p.write_text('\n'.join(lines)+'\n','utf8')
ext=[m for m,b in r.index if b=='Chance'][:15]
heads=[m for m,b in r.index if b=='Chance'][15:35]
blocks=[('Flash',ext[7:11]),('Flash + history',ext[8:11:2]),('History',ext[7:11]),('Chance',ext[7:11]),('Chance',ext[11:]),('History',ext[11:])]
inject('external',[[(m,'Chance')] for m in ext],[-1],['$p_R$'])
inject('families',[[(m,b)] for b,ks in blocks for m in ks],[4],['$p_R$'])
inject('adapter_delta',[[k] for k in f.loc[('adapters','rank')].index],[4],['$p_R$'])
inject('frozen',[[(m,'Chance'),(m,'History')] for m in heads],[4,7],['$p_R$ vs. .5','$p_R$ vs. H'])
post=sorted(f.loc[('later','rank')].index)
inject('post',[[k] for k in post],[6],['$p_R$'],l)
def ci(a,k):return f'$[{a[k+"_lo"]:+.2f},{a[k+"_hi"]:+.2f}]$'
out=[r"""\begin{table*}[tp]\centering
\caption{Paired changes in percentage points. For each external contrast, H1 and H2 are the two cohort estimates. The pooled bootstrap allows the cohort counts to vary. The fixed bootstrap retains eight and sixteen repositories. The last column uses a paired cluster $t$ interval. All intervals are marginal 95\% intervals.}
\label{t:precision62}\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrr@{}}\toprule
Contrast & H1 & H2 & Mean & Pooled bootstrap & Fixed bootstrap & Cluster $t$\\\midrule
\multicolumn{7}{@{}l}{\textit{A. Legacy changes across 39 parents}}\\ """]
def line(name,a,external=False):
 h=[f'$ {a[k]:+.2f}$' for k in ['H1','H2']] if external else ['--','--']
 out.append(' & '.join([name,*h,f'$ {fmt(a.gap)}$',ci(a,'pooled'),ci(a,'fixed') if external else '--',ci(a,'t')])+r'\\')
for k,n in [('HDP_Random_LR','Random LR'),('TargetOnly_MeanRank','Target rank')]:
 for x in ['B-A','C-B']:line(n+' $'+x+'$',s.loc[(k,x)])
line('Random LR vs. target rank',l.loc[('HDP_Random_LR','TargetOnly_MeanRank')])
out.append(r'\midrule\multicolumn{7}{@{}l}{\textit{B. External score minus history across 24 repositories}}\\')
for m in ext[1:]+['Tie Flash','Tie Astra','Tie Opus']:line(m,r.loc[(m,'History')],True)
out.append(r'\midrule\multicolumn{7}{@{}l}{\textit{C. Additional comparisons on the same repositories}}\\')
for n,k,b in [('Fusion vs. Flash','Flash + history','Flash'),('Astra vs. Flash, both fused','Astra + history','Flash + history'),('Jina LoRA vs. frozen linear','Jina LoRA','jina_code_v2 linear_base'),('Qwen LoRA vs. frozen linear','Qwen 1.5B LoRA','qwen25_coder_1_5b linear_base')]:line(n,r.loc[(k,b)],True)
out.append(r"""\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{.95\textwidth}\footnotesize
Legacy stage changes use the decomposition scores. The between-rule contrast uses the archived matching. Linear and MLP rows in Panel B use UniXcoder. Tie rows change only tied history decisions, counting all 240 pairs. Fusion in Panel C adds history to Flash. The two adapter comparisons change more than the training procedure.
\end{minipage}\end{table*}""")
(D/'precision62.tex').write_text('\n'.join(out)+'\n','utf8')

out=[r"""\begin{table*}[tp]\centering
\caption{How the family and statistic affect Holm adjustment. Each pair of columns uses the same test before and after expanding the set of contrasts. The rank columns condition on the observed absolute differences.}
\label{t:family62}\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcrrrrrr@{}}\toprule
 & & \multicolumn{2}{c}{Asymptotic ranks} & \multicolumn{2}{c}{Exact ranks} & \multicolumn{2}{c}{Exact mean flips}\\
Contrast & Tests & Local & Wider & Local & Wider & Local & Wider\\\midrule"""]
items=[('ENTL vs. Random LR','HDP_ENTL_2023','HDP_Random_LR','later','all_HDP_Random_LR'),
('CodeT5+ MLP +R+P vs. history',heads[3],'History','heads_History','expanded_History'),
('Astra fusion vs. Flash','Astra + history','Flash','block1','judges'),
('Astra vs. Flash, both fused','Astra + history','Flash + history','block2','judges'),
('Astra fusion vs. history','Astra + history','History','block3','expanded_History'),
('Jina LoRA vs. chance','Jina LoRA','Chance','block5','expanded_Chance'),
('Astra on ties vs. history','Tie Astra','History','ties','expanded_History')]
for label,k,b,u,v in items:
 def a(tag,typ):return f.loc[(tag,typ,k,b)]
 line=[label,str(int(a(u,'rank').n))+r'$\to$'+str(int(a(v,'rank').n))]
 for typ in ['asym','rank','flip']:
  for tag in [u,v]:line.append(pv(a(tag,typ).Holm) if (tag,typ,k,b) in f.index else '--')
 out.append(' & '.join(line)+r'\\')
out.append(r"""\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{.96\textwidth}\footnotesize
The rows illustrate sensitivity to analysis choices made after inspection. Dashes denote an uncomputed flip test for the legacy contrast. The artifact reports raw, Holm and BH values for every member of each family.
\end{minipage}\end{table*}""")
(D/'family62.tex').write_text('\n'.join(out)+'\n','utf8')

