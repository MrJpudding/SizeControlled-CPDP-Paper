"""Reconstruct eligibility, agreement and score inventory. Does not expose the private label crosswalk."""
from pathlib import Path
import ast,hashlib,pandas as pd,numpy as np,sys
def get(name):return pd.read_csv(name+'.csv',float_precision='round_trip')
m=pd.concat([get('src/v17_3_en/data/primary_5seed_gelu_holdout'+k+'_pairs') for k in ['8','2']])
x=m[['pair_id','repo','cb','cc','linear_base']].copy()
x['stratum']=np.select([x.cb==x.cc,((x.cb>x.cc)&(x.linear_base==0))|((x.cb<x.cc)&(x.linear_base==1))],['tie','opposite'],'outside')
assert x.pair_id.nunique()==240 and x.stratum.value_counts().to_dict()==dict(tie=39,opposite=80,outside=121)
x.to_csv('frame79.csv',index=False)
blocks=get('rating_blocks79').values
assert blocks.shape==(24,25) and (blocks>=0).all()
assert np.array_equal(np.sort(blocks.sum(1)),np.sort(x[x.stratum!='outside'].groupby('repo').size()))
assert (blocks.sum(0).reshape(5,5)==get('review_counts').values[:,1:]).all()
rng=np.random.default_rng(42)
w=np.array([np.bincount(v,minlength=24) for v in rng.integers(24,size=(50000,24))])
v=(np.vstack([np.ones(24,int),w])@blocks).reshape(-1,5,5)
n=v.sum((1,2));po=v.trace(axis1=1,axis2=2)/n;pe=(v.sum(1)*v.sum(2)).sum(1)/n**2
assert (pe<1).all()
res=[]
for name,a in [('agreement',po),('kappa',(po-pe)/(1-pe))]:
 res.append([name,a[0],*np.percentile(a[1:],[2.5,97.5])])
print(res)
pd.DataFrame(res,columns=['stat','point','lo','hi']).to_csv('agreement79.csv',index=False)
j=get('review_decoder79').set_index('sample')
assert (j.strong+j.gain-j.loss==j.relaxed).all()
assert (j.loc['resolved', ['n','strong','relaxed']].values==[76,41,38]).all()
for key in ['strong','relaxed','n','gain','loss']:assert j.loc['all',key]==j.loc['other',key]+j.loc['resolved',key]
joined=get('decoder77').merge(x,on=['pair_id','repo'],validate='1:1')
for key in ['strong','relaxed']:assert joined.loc[joined.stratum!='outside',key].sum()==j.loc['all',key]
for f in ['blank_rating79','blank_decision79']:assert get(f).empty
settings=get('config68')
assert settings.method.nunique()==28
for fn,group in settings.groupby('file'):
 tree=ast.parse(Path('implementation_'+fn+'.txt').read_text('utf8'))
 for r in group.itertuples():
  func=next(node for node in tree.body if getattr(node,'name','')==r.function)
  assert hashlib.sha256(ast.dump(func).encode()).hexdigest()==r.ast_sha256
files=['modules.npz','additional25.npz','expanded_scores.npz']
packs=[np.load(f) for f in files]
cells=get('expanded_cells').set_index(['target','method'])
pairs=pd.read_csv(next(Path('inputs').rglob('stage1_matched_pairs_detail.csv')))
items=[]
output=None
if len(sys.argv)>1:
 output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=False)
for (family,name),g in pairs.groupby(['family','project']):
 t=family+'/'+name
 y=packs[0][t+'/y'].ravel()
 frame=pd.DataFrame(dict(row_index=np.arange(len(y)),positive=y))
 for method in settings.method:
  k=t+'/'+method
  i=next(i for i,z in enumerate(packs) if k in z.files)
  score=packs[i][k].ravel()
  assert len(score)==len(y) and np.isfinite(score).all()
  c=(1+np.sign(score[g.pos_row_idx]-score[g.neg_row_idx])).mean()/2
  assert abs(c-cells.loc[(t,method),'C'])<1e-12
  items.append([t,method,files[i],k,len(score),score.dtype.str,hashlib.sha256(score.tobytes()).hexdigest(),c])
  frame[method]=score
 if output:frame.to_csv(output/(family+'_'+name+'.csv'),index=False,float_format='%.17g')
assert len(items)==2100
pd.DataFrame(items,columns=['target','method','pack','array','n','dtype','value_sha256','paired']).to_csv('scores79.csv',index=False)
print('28 method bindings and 2100 reconstructed score vectors checked.',sum(r[4] for r in items))

