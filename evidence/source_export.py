from pathlib import Path
import pandas as pd,numpy as np,sys
ev=Path(__file__).resolve().parent
root=Path(sys.argv[1])
q=pd.read_csv(ev/'matching25_pairs.csv').query("scheme=='assigned_C'")
source=np.load(ev/'source_ranks38.npz')
plan=pd.read_csv(root/'plan.csv')
labels=pd.read_csv(ev/'eligibility.csv').set_index('target').parent.to_dict()
models=sorted(plan.method.unique())
files={'methods':np.array(models)}
M=np.load(ev/'modules.npz')
for t,d in plan.groupby('target'):
 p=q[q.target==t]; n=len(M[t+'/y'].ravel())
 keys=list(source[t+'/sources'])
 assert set(keys)=={s for s in labels if s.split('/')[0]!=t.split('/')[0] and labels[s]!=labels[t]}
 out=[]
 for m in models:
  with np.load(root/'cells'/f'{int(d.k.iloc[0]):02}_{m}.npz') as a:
   assert str(a['target'])==t and str(a['method'])==m
   ranks=a['ranks'];src=list(a['keys'])
   assert set(src)==set(keys) and len(keys)==len(src)
   y=(ranks[:,p.pos_row_idx.values]-ranks[:,p.neg_row_idx.values])*2*n
   assert np.abs(y-y.round()).max()<1e-7
   out.append(y.round().astype('int32')[[src.index(k) for k in keys]])
 files[t]=np.stack(out)
assert len(files)==72
np.savez_compressed(ev/'source_delta.npz',**files)

