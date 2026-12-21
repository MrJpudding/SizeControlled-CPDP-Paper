from pathlib import Path
import numpy as np,pandas as pd
def read(k):return pd.read_csv(k+'61.csv',float_precision='round_trip')
q,b,s,d,h=map(read,['protocol','degree','cells','draws','loo'])
def write(k):
 Path('../generated/'+k+'61.tex').write_text('\n'.join(out)+'\n',encoding='utf8')
cols=['size','rank','lr','gap']
def stats(v):
 x=v.groupby('parent')[cols].mean()
 z=x.gap.to_numpy()
 ix=np.random.default_rng(42).integers(len(x),size=(50000,len(x)))
 ci=np.quantile(z[ix].mean(1),[.025,.975])
 return [len(v),len(x),v.edges.sum(),*x.mean(),*ci]
rows=[];margins=[];support=[]
for w in (5,10,20):
 z=q[q.width==w]
 sub=set.intersection(*(set(v.target) for _,v in z.groupby('protocol')))
 for k,v in z.groupby('protocol'):
  for key,x in [('available',v),('common',v[v.target.isin(sub)])]:
   rows.append([w,key,k,*stats(x)])
 a=s[s.width==w].groupby(['parent','method'])[['selection','assignment']].mean()
 assert a.shape==(39*28,2)
 r=a.groupby('method').mean()*100
 r['margin']=r.selection.abs()-r.assignment.abs()
 r['width']=w
 margins.append(r.reset_index())
 for label in (1,0):
  x=b[(b.width==w)&(b.label==label)]
  counts=np.repeat(x.degree.to_numpy(),x.modules)
  assert len(counts)==(18720 if label else 111242)
  assert counts.sum()==z[z.protocol=='raw'].edges.sum()
  assert x.retained.sum()==z[z.protocol=='assigned'].edges.sum()
  for lo,hi in [(0,0),(1,1),(2,9),(10,99),(100,10**8)]:
   y=x[x.degree.between(lo,hi)]
   support.append([w,label,lo,y.modules.sum(),y.retained.sum(),y.retained.sum()/y.modules.sum(),*np.quantile(counts,[.25,.5,.75])])
v=pd.DataFrame(rows,columns='width support protocol releases parents edges size rank lr gap lo hi'.split())
m=pd.concat(margins)
c=pd.DataFrame(support,columns='width label lower modules retained rate q25 median q75'.split())
for k,x in [('compare',v),('margins',m),('coverage',c)]:x.to_csv(k+'61.csv',index=False)
print(v.round(5).to_string(index=False));print(c[c.width==10].round(4).to_string(index=False))
print(m.loc[m.groupby('width').margin.transform('min')==m.margin])
out=[r"""\begin{table*}[tp]\centering
\caption{Caliper sensitivity with fixed module scores. Panel A uses all 75 releases. Panel B compares protocols on the intersection of supported releases at each width. Rank denotes target mean rank. Gaps are Random LR minus Rank in percentage points with paired 95\% parent bootstrap intervals.}
\label{t:width61}\footnotesize\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrrrr@{}}\toprule
\multicolumn{8}{@{}l}{\textit{A. One-to-one assignment and the ordering of changes across 28 rules}}\\
Width & Eligible edges & Eligible pos. & Eligible neg. & Pairs & Rank & Random LR & $|B-A|>|C-B|$\\\midrule"""]
for w in (5,10,20):
 z=v[(v.width==w)&(v.support=='available')].set_index('protocol')
 a=z.loc['assigned']
 n=c[(c.width==w)&(c.lower>0)].groupby('label').modules.sum()
 out.append(f'{w}\\% & {z.loc["raw","edges"]:,} & {n[1]:,} & {n[0]:,} & {a.edges:,} & {a["rank"]:.4f} & {a.lr:.4f} & {(m[m.width==w].margin>0).sum()}/28'+r'\\')
out.append(r"""\midrule
\multicolumn{8}{@{}l}{\textit{B. Protocols on common support}}\\
Width & Protocol & Releases / parents & Comparisons & Size & Rank & Random LR & Gap [95\% CI]\\\midrule""")
for w in (5,10,20):
 if w>5:out.append(r'\addlinespace')
 for k,label in zip(['raw','balanced','exact','assigned'],['All edges','Direction balanced','Equal length','Assigned']):
  a=v[(v.width==w)&(v.support=='common')&(v.protocol==k)].iloc[0]
  out.append(f'{w}\\% & {label} & {a.releases} / {a.parents} & {a.edges:,} & {a["size"]:.4f} & {a["rank"]:.4f} & {a.lr:.4f} & $ {100*a.gap:+.2f}~[{100*a.lo:+.2f},{100*a.hi:+.2f}]$'+r'\\')
out.append(r"""\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{.95\textwidth}\footnotesize
Panel A counts rules after averaging release scores within parents and then across parents. Panel B preserves the equal-length share within each release when balancing directions. Counts describe comparisons, not independent observations. Intervals use 50,000 common draws within each width (seed 42).
\end{minipage}\end{table*}""")
write('width')

out=[r"""\begin{table*}[tp]\centering
\caption{Who enters the 10\% matching and how the choice of unit changes the ranking. Panel A pools modules across releases before computing retention. Panel B uses the same 1,000 identity draws for every row.}
\label{t:draw61}\footnotesize\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}lrrrrrr@{}}\toprule
\multicolumn{7}{@{}l}{\textit{A. Number of distinct eligible partners before assignment}}\\
&\multicolumn{3}{c}{Positive modules}&\multicolumn{3}{c}{Negative modules}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Partners & Total & Retained & Rate & Total & Retained & Rate\\\midrule"""]
for lo,label in zip([0,1,2,10,100],['0','1','2--9','10--99','100 or more']):
 line=[label]
 for y in (1,0):
  z=c[(c.width==10)&(c.label==y)&(c.lower==lo)].iloc[0]
  line.extend([f'{int(z.modules):,}',f'{int(z.retained):,}',f'{100*z.rate:.1f}\\%'])
 out.append(' & '.join(line)+r'\\')
out.append(r"""\midrule
\multicolumn{7}{@{}l}{\textit{B. Random LR minus target mean rank in percentage points}}\\
Unit & 2.5th & Median & 97.5th & LR leads & Tied & Rank leads\\\midrule""")
for name in ['parent','release','pair']:
 a=d[name]
 lo,mid,hi=a.quantile([.025,.5,.975])
 out.append(f'{name.title()} & $ {lo:+.2f}$ & $ {mid:+.2f}$ & $ {hi:+.2f}$ & {sum(a>1e-12)} & {sum(abs(a)<=1e-12)} & {sum(a< -1e-12)}'+r'\\')
out.append(r"""\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{.91\textwidth}\footnotesize
The percentile ranges describe changes across draws conditional on the archived length slots. They do not quantify sampling uncertainty across projects. Differences within $10^{-12}$ percentage points of zero count as ties.
\end{minipage}\end{table*}""")
write('draw')
assert len(h)==117 and h.query("omitted=='PROMISE/prop' and unit=='pair'").reversals.item()==55
assert len(q.query("width==10 and protocol=='balanced'"))==75
assert m[m.margin<=0].method.tolist()==['HDP_KSETE_2021']

