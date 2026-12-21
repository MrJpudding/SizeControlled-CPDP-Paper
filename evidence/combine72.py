from pathlib import Path
import pandas as pd,numpy as np
import sys
s=Path('.')
old=np.load(s/'source_ranks38.npz')
data={}
for p in sorted(Path(sys.argv[1]).glob('*.npz')):
 t=p.stem.replace('__','/')
 with np.load(p) as f:
  assert not f['cross_replay_changes'].any()
  assert list(f['methods'])==['HDP_PCA','HDP_CORAL']
  names=list(f['sources'])
  order=list(old[t+'/sources'])+list(f['sources'][f['same']])
  assert len(order)==len(set(order))==len(names)
  data[t+'/sources']=order
  data[t+'/ranks']=f['ranks'][:,[names.index(n) for n in order]].astype('uint16')
  assert data[t+'/ranks'].max()<=2*f['ranks'].shape[2]<65536
assert len(data)==150
np.savez_compressed(sys.argv[2],**data)
print(Path(sys.argv[2]).stat().st_size)
