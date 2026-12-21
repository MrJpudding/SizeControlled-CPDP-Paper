"""Combine private per-target output files into the anonymous offline archive."""
import numpy as np,pandas as pd,sys
from pathlib import Path
root=Path(sys.argv[1])
with np.load(root/'groups73.npz') as g:a=dict(g)
for r in pd.read_csv(root/'audit73.csv').itertuples():
 if r.pairs:
  with np.load(root/(r.target.replace('/','__')+'.npz')) as x:
   a[r.target+'/sources']=x['sources']
   a[r.target+'/ranks']=x['ranks']
assert len(a)==371
np.savez_compressed(sys.argv[2],**a)
