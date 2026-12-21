from pathlib import Path
import pandas as pd,json
m=pd.read_csv('methods60.txt',sep='|',names='method name function citation operation'.split())
m=m.merge(pd.read_csv('functions60.csv').query('function in @m.function'),on='function',how='left',validate='1:1')
hashes=json.loads(Path('refit_inputs.json').read_text())
assert len(m)==28 and all(hashes[x.file]==x.sha256 for x in m.itertuples())
d=pd.read_csv('direct60.csv')
assert len(d)==75 and d.first_feature.sum()==d.clami_relaxations.sum()==0
s=pd.read_csv('summary60.csv').set_index('method')
assert set(m.method[4:])==set(s.index) and len(s)==24 and (s.sources==2916).all()
m['input']=['unlabeled target']*4+['labeled source + unlabeled target']*24
m['unit']=['target']*4+['edge']*24
m['scored']=[75]*4+[2916]*24
m['role']=['control' if k=='-' else ('proxy' if 'proxy' in n else 'variant') for k,n in zip(m.citation,m.name)]
m['offline']=['module scores']*4+['module scores + matched source differences']*24
m['reported_flags']=['NA','0','NA','0']+[str(s.loc[k,'reported']) for k in m.method[4:]]
m['construct_switches']=[int(s.loc[k,'substitutions']) if k=='HDP_Construct' else 'NA' for k in m.method]
m.to_csv('provenance60.csv',index=False)
out=[r"""\begin{table*}[tp]
\centering
\caption{Implementation audit. Each target-only rule scored 75 releases. Each transfer rule returned scores on all 2,916 eligible edges, including flagged edges. Citations identify the motivating work. The package supports rescoring all rows and recovering matched source votes for both transfer blocks. Full training requires external inputs.}
\label{t:variants}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrp{.565\textwidth}@{}}
\toprule
Local rule & Status & Flags & Scoring path or departure from the motivating design\\
"""]
for i,x in m.iterrows():
 if i in (0,4,16):
  title={0:'Target metrics only, without labels',4:'Core transfer rules using labeled source and unlabeled target metrics',16:'Later transfer rules with the same label access'}[i]
  out.append(r'\midrule\multicolumn{4}{@{}l}{\textit{'+title+r'}}\\')
 cite='' if x.citation=='-' else r'~\cite{'+x.citation+'}'
 out.append(x['name']+cite+' & '+x.role+' & '+x.reported_flags+' & '+x.operation+r'\\')
out.append(r"""\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{.98\textwidth}\footnotesize
Flags count recorded fallbacks. For Complexity and CLAMI they count first-column substitutions and relaxed filtering, respectively. NA indicates a direct score. A zero can reflect a constant false return from the wrapper. The Construct switch is audited separately in the text.
\end{minipage}
\end{table*}""")
def write(name):Path('../generated/'+name+'.tex').write_text('\n'.join(out)+'\n','utf8')
write('provenance60')
out=[r"""\begin{table*}[tp]
\centering
\caption{One random source versus the rank ensemble on the same matched pairs. Single draws a release uniformly. Parent draws a source parent uniformly, then a release within it. The difference is Single minus Ensemble in percentage points. Intervals resample target parents and are unadjusted. All-tie counts edges on which every matched pair ties.}
\label{t:single60}
\small
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}lrrrrcr@{}}
\toprule
Transfer rule & Ensemble & Single & Parent & Difference & 95\% interval & All-tie\\
"""]
for i,x in m.iloc[4:].iterrows():
 if i in (4,16):out.append(r'\midrule')
 a=s.loc[x.method]
 out.append(x['name']+f' & {a.ensemble:.4f} & {a.single:.4f} & {a.balanced:.4f} & $ {a.gap*100:+.2f}$ & $[{a.lo*100:+.2f},{a.hi*100:+.2f}]$ & {int(a.all_tie)}'+r'\\')
out.append(r'\bottomrule\end{tabular}\end{table*}')
write('single60')


