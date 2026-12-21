"""Source-family sensitivity. Only doubled midranks are needed, never target labels for fitting."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
def read(p):return pd.read_csv(p,float_precision='round_trip')
d=read('lineage68.csv').set_index('target')
par=d.parent.to_dict()
q=read(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
q['target']=q.family+'/'+q.project
m=np.load('modules.npz');old=np.load('additional25.npz');src=np.load('source_ranks38.npz')
lib=np.load('library72.npz')
prev=read('expanded_cells.csv').set_index(['method','target'])
assert len(par)==75 and d.sha256.nunique()==75
cells=[];edges=[];changed_rounding=0
for t,g in q.groupby('target'):
 y=m[t+'/y'].ravel();length=m[t+'/ManualDown_Size'].ravel()
 x,z=np.flatnonzero(y==1),np.flatnonzero(y==0)
 h,k=g.pos_row_idx.values,g.neg_row_idx.values
 n=len(y)
 def eligible(i,j):
  a=np.sort(length[j])
  return i[np.searchsorted(11*a,10*length[i])<np.searchsorted(10*a,11*length[i],'right')]
 e,u=eligible(x,z),eligible(z,x)
 names=list(lib[t+'/sources']);ranks=lib[t+'/ranks'].astype(np.int64)
 assert len(set(names))==len(names) and set(names)=={s for s in par if par[s]!=par[t]}
 assert ranks.shape==(2,len(names),n) and np.all(ranks.sum(axis=2)==n*(n+1))
 same=np.array([d.at[s,'family']==d.at[t,'family'] for s in names])
 parents=np.array([par[s] for s in names])
 assert list(np.array(names)[~same])==list(src[t+'/sources']) and same.any()
 for j,name in enumerate(names):
  edges.append([t,name,par[t],par[name],int(same[j]),sum(parents==par[name]),sum((parents==par[name])&(same==same[j]))])
 for i,model in enumerate(['HDP_PCA','HDP_CORAL']):
  r=ranks[i]
  assert np.array_equal(r[~same][:,[h,k]]/(2*n),src[t+'/ranks'][list(src['__methods__']).index(model)])
  archived=old[t+'/'+model].ravel()
  original=(r[~same]/(2*n)).cumsum(0)[-1]/(~same).sum()
  assert np.array_equal(original,archived),(t,model,np.abs(original-archived).max())
  for pool,mask in [('cross',~same),('all',np.ones(len(same),bool)),('same',same)]:
   a=r[mask]
   names2,ix,counts=np.unique(parents[mask],return_inverse=True,return_counts=True)
   mul=np.lcm.reduce(counts)//counts[ix]
   assert mul.sum()*2*n<2**53
   for weight,score in [('floating',(a/(2*n)).cumsum(0)[-1]/len(a)),('dataset',a.sum(0)),('parent',mul@a)]:
    def auc(v,w):
     ranks1=rankdata(np.r_[score[v],score[w]])
     return (ranks1[:len(v)].sum()-len(v)*(len(v)+1)/2)/(len(v)*len(w))
    if weight=='floating':credit0=np.sign(score[h]-score[k])
    if weight=='dataset' and pool=='all' and model=='HDP_PCA':changed_rounding+=int(np.sum(credit0!=np.sign(score[h]-score[k])))
    vals=np.array([auc(x,z),auc(e,u),auc(h,k),np.mean((1+np.sign(score[h]-score[k]))/2)])
    if pool=='cross' and weight=='floating':np.testing.assert_allclose(vals,prev.loc[(model,t),['A','E','B','C']].values.astype(float),atol=1e-13,rtol=0)
    cells.append([model,t,par[t],pool,weight,len(a),len(counts),*vals,int((score[h]==score[k]).sum()),int(np.sum(np.sign(score[h]-score[k])!=np.sign(archived[h]-archived[k])))])
ed=pd.DataFrame(edges,columns='target source target_parent source_parent same_family multiplicity_all multiplicity_subset'.split())
assert (ed.same_family==0).sum()==2916 and not (ed.target_parent==ed.source_parent).any()
ed.to_csv('edges72.csv',index=False)
c=pd.DataFrame(cells,columns='method target parent pool weight sources groups A E B C ties changed'.split())
assert len(c)==1350
c['selection']=c.B-c.A;c['assignment']=c.C-c.B
c.to_csv('cells72.csv',index=False,float_format='%.14g')
idx=np.random.default_rng(42).integers(39,size=(50000,39))
rows=[]
for model,f in c.groupby('method'):
 for (pool,weight),g in f.groupby(['pool','weight']):
  a=g.groupby('parent')[['A','E','B','C','selection','assignment']].mean()
  b=f[(f.pool=='cross')&(f.weight==weight)].groupby('parent').C.mean()
  z=a.C-b
  lo,hi=np.percentile(z.to_numpy()[idx].mean(1),[2.5,97.5])
  rows.append([model,pool,weight,g.sources.sum(),*a.mean().values,z.mean(),lo,hi,g.ties.sum(),g.changed.sum(),int((z>0).sum()),int((z<0).sum())])
o=pd.DataFrame(rows,columns='method pool weight edges A E B C selection assignment delta low high ties changed up down'.split())
o.to_csv('summary72.csv',index=False,float_format='%.13g')
print(o[['method','pool','weight','edges','A','B','C','delta','low','high','changed']].round(5).to_string(index=False))
print(ed.groupby(ed.target.str.split('/').str[0]).same_family.sum())

assert changed_rounding==2
assert len(ed)==5396 and ed.same_family.sum()==2480
assert (o.selection.abs()>o.assignment.abs()).all()
lines=[r'\begin{table*}[tp]\centering\footnotesize',
 r'\caption{Sensitivity to source eligibility for two transfer rules. Cross excludes the target family, Within uses only that family, and Both combines them. All exclude the target parent. Dataset gives each source table one vote. Parent shares one vote among its eligible tables. Each difference in matched concordance $C$ uses Cross with the same weighting as its reference.}\label{t:library72}',
 r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrrr@{}}\toprule',
 r'Rule & Source weight & Pool & Edges & $A$ & $E$ & $B$ & $C$ & Difference in pp [95\% CI]\\\midrule']
for method in ['HDP_PCA','HDP_CORAL']:
 for weight in ['dataset','parent']:
  if method!='HDP_PCA' or weight!='dataset':lines.append(r'\midrule')
  for pool,desc in [('cross','Cross'),('same','Within'),('all','Both')]:
   r=o[(o.method==method)&(o.pool==pool)&(o.weight==weight)].iloc[0]
   base=pool=='cross'
   lines.append(' & '.join([method[4:] if base else '',weight.capitalize() if base else '',desc,f'{r.edges:,}',*[f'{r[k]:.4f}' for k in 'AEBC'],'--' if base else f'{r.delta*100:+.2f} [{r.low*100:+.2f}, {r.high*100:+.2f}]'])+r'\\')
lines.extend([r'\bottomrule\end{tabular*}\par\smallskip',
r'\begin{minipage}{.97\textwidth}\footnotesize The same 75 targets and 15,428 pairs contribute throughout. Source ranks use exact midrank arithmetic. Intervals resample 39 target parents jointly across conditions while holding source scores fixed. These exploratory contrasts have no multiplicity adjustment.\end{minipage}\end{table*}'])
Path('../generated/library72.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')


