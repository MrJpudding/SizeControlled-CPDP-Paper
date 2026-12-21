from pathlib import Path
import json
import pandas as pd
import numpy as np
d=pd.read_csv('inputs68.csv')
d['family']=d.target.str.split('/').str[0]
pairs=pd.read_csv(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
d['pairs']=d.target.map((pairs.family+'/'+pairs.project).value_counts())
p=json.loads(next(Path('inputs').rglob('p0_4_rerun_manifest_sha256.json')).read_text('utf-8-sig'))
assert d.set_index('target').parent.to_dict()==p['corrected_parent_mapping']
d['sources']=[sum((d.family!=r.family)&(d.parent!=r.parent)) for r in d.itertuples()]
assert (d.original==d.modules+d.removed).all() and (d.zero==d.removed).all()
assert (d.target.nunique(),d.parent.nunique(),d.sources.sum(),d.original.sum(),d.modules.sum(),d.pairs.sum())==(75,39,2916,136167,129962,15428)
x=pd.read_csv('expanded_cells.csv',float_precision='round_trip')
assert len(x)==2100 and len(x.merge(d,on=['target','pairs','parent']))==2100
d.to_csv('lineage68.csv',index=False)
g=d.groupby('family').agg(dict(target='size',parent='nunique',original='sum',removed='sum',removed_positive='sum',modules='sum',positives='sum',pairs='sum'))
g.loc['Total']=g.sum()
g.loc['Total','parent']=39
print(g.to_string(),(d.removed>0).sum())
a=[r'\begin{table*}[tp]\centering',r'\caption{Input coverage before matching. Parent counts overlap because Lucene occurs in two families. Positive counts refer to the recorded defect label. Each pair uses two distinct retained rows.}\label{t:lineage68}',r'\footnotesize\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}\toprule',r'Family & Tables & Parents & Input rows & Zero LOC & Positive among zeros & Retained & Positive retained & Pairs\\\midrule']
for f,row in g.iterrows():
 if f=='Total':a.append(r'\midrule')
 a.append(' & '.join([{'RELINK':'ReLink','SOFTLAB':'SoftLab'}.get(f,f)]+[format(j,',') for j in row])+r'\\')
Path('../generated/lineage68.tex').write_text('\n'.join(a+[r'\bottomrule\end{tabular*}\end{table*}'])+'\n',encoding='utf8')
out=[]
for tag,sub in [('all',x),('omit_MC1_PC5',x[~x.target.isin(['NASA/MC1','NASA/PC5'])])]:
 m=sub.groupby(['parent','method'])[['selection','assignment','C']].mean()
 s,t,c=[m[k].unstack() for k in m.columns]
 n=len(s)
 idx=np.random.default_rng(42).integers(n,size=(50000,n))
 w=np.array([np.bincount(v,minlength=n) for v in idx])/n
 gaps=np.abs(w@s.values)-np.abs(w@t.values)
 joint=(gaps>0).all(axis=1).mean()
 print(tag,n,joint,(s.mean().abs()>t.mean().abs()).sum(),c.HDP_Random_LR.mean()-c.TargetOnly_MeanRank.mean())
 for j,k in enumerate(s):
  out.append([tag,n,k,s[k].mean(),t[k].mean(),c[k].mean(),(gaps[:,j]>0).mean(),joint])
pd.DataFrame(out,columns='subset parents method selection assignment C marginal joint'.split()).to_csv('influence68.csv',index=False,float_format='%.12g')
b=pd.read_csv('bindings68.csv')
v=pd.read_csv('provenance60.csv').merge(b,how='left',validate='1:1').merge(pd.read_csv('dictionary66.csv')[['method','display']],on='method',validate='1:1')
assert len(v)==28 and v.ast_sha256.notna().all()
v['settings']="""LOC ordering
Complexity name priority then substring then first feature
Average target feature percentile ranks
Median pseudo-labels and inconsistency screening
10 draws up to 5 features
10 draws up to 5 features with sign reversal
Cap 5
Switch to Spearman below 2 shared groups
Screen up to available count using max(k,ceil(.15 ds)), KS p>.05, top k if fewer than two
Up to 5 clusters, KS pairing
Cap min(5,ds,dt,ns-1,nt-1)
Up to 5, diagonal ridge .001
5th to 95th percentiles, up to 50 anchors, iteration limit 800
Unit ridge, up to 15 kernel components, logistic iteration limit 2000
Identity penalty on aligned coordinates
Identity penalty with size residualization
6 iterations, requested max(4,min(16,ds,dt))
3 alignments, PCA cap 8, 40 trees depth 6
3 spectral views cap 12 each, CCA ridge .01 cap 8, logistic C=.5
Spectral cap 20, CCA ridge .01 cap 14, LR RF ET .4 .3 .3, forests 60 trees depth 6
max(min(5,ds),ceil(.7 ds)), C=1
150 per domain cap, epsilon .06, 10 outer, 20 Sinkhorn
AdamW 35 epochs lr .003 weight decay .0001
3 iterations CCA ridge .01 cap 14 C=1
AdamW 35 epochs lr .003 weight decay .0001
AdamW 35 epochs lr .003 weight decay .0001
AdamW 35 epochs lr .003 weight decay .0001
AdamW 3 local rounds of 12 epochs lr .003 weight decay .0001""".splitlines()
v.to_csv('config68.csv',index=False)
u=pd.read_csv('trail68.csv').dropna().local_utc
assert len(u)==4 and u.iloc[0]==u.iloc[1]<u.iloc[2]<u.iloc[3]

assert round(out[0][-1],4)==.3759 and round(joint,5)==.29936
assert list(s.columns[s.mean().abs()<=t.mean().abs()])==['HDP_SizeResidual_TCA']
assert int(d.removed_positive.sum())==40
assert list(v.method)=='ManualDown_Size SingleMetric_Complexity TargetOnly_MeanRank CLAMI HDP_Random_LR HDP_Random_SignFlip_LR HDP_Spearman HDP_Construct HDP_KS_Nam HDP_FeSCH HDP_PCA HDP_CORAL HDP_CCA_Plus HDP_CTKCCA_Fixed HDP_TCA HDP_SizeResidual_TCA HDP_HDA_2018 HDP_TSEL_2019 HDP_MVSE_2019 HDP_KSETE_2021 HDP_DTRMM_2023 HDP_OT_EGW_2023 HDP_ENTL_2023 HDP_JIFA_2024 HDP_MNAFM_2025 HDP_PEAPOD_2025 HDP_FD_HDP_2026 HDP_FedCPDP_2026'.split()
rows=[r'\begin{table*}[tp]\centering',r'\caption{Selected implementation settings for the 28 local rules. The feature counts are $d_s,d_t$, the sample sizes $n_s,n_t$, and $k$ denotes the alignment width. Caps are upper bounds. The two proxies differ from the published procedures.}\label{t:config68}',r'\footnotesize\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lp{.68\textwidth}@{}}\toprule',r'Rule & Local setting or decision rule\\\midrule']
for i,r in v.iterrows():
 if i in (24,25,26):continue
 if i in (4,16):rows.append(r'\midrule')
 name=r.display if i!=22 else 'ENTL, MNAFM, PEAPOD, FD-HDP'
 txt=r.settings.replace('ds',r'$d_s$').replace('dt',r'$d_t$') if i in [8,10,16,20] else r.settings
 txt=txt.replace('ns-1',r'$n_s-1$').replace('nt-1',r'$n_t-1$').replace('p>.05',r'$p>0.05$')
 rows.append(name+' & '+txt+r'\\')
Path('../generated/config68.tex').write_text('\n'.join(rows+[r'\bottomrule\end{tabular*}\end{table*}'])+'\n',encoding='utf8')

