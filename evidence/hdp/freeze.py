from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys
ev,cache=map(Path,sys.argv[1:3])
d=pd.concat([pd.read_csv('run%d/index.csv'%i) for i in range(2)]).sort_values('id').reset_index(drop=True)
pd.testing.assert_frame_equal(d,pd.read_csv('flip/index.csv'))
k=pd.read_csv(ev/'ks_edges42.csv')
assert np.array_equal(d.id,np.arange(2916))
for col in ['source','target']:
 assert ('data/'+k[col].str.replace('/','__')+'.arff').equals(d[col])
 d[col]=k[col]
a=np.load(ev/'modules.npz')
pack={}
hashes={}
for t,g in d.groupby('target'):
 path=cache/(t.replace('/','__')+'.npz')
 hashes[t]=hashlib.sha256(path.read_bytes()).hexdigest()
 n=len(a[t+'/y'].ravel())
 with np.load(path) as ranks:
  for r in g.itertuples():
   i=r.id
   f=Path('run%d'%(i%2))/(str(i)+'.bin')
   other=Path('flip')/f.name
   assert f.exists()==other.exists()==bool(r.nmatch)
   if r.nmatch:
    assert f.read_bytes()==other.read_bytes()
    prob=np.fromfile(f,dtype='>f8').astype(float)
    assert len(prob)==n and np.all((prob>=0)&(prob<=1))
    pack['p%d'%i]=prob
   x=ranks['HDP_KS_Nam/'+r.source]*2*n
   assert len(x)==n and np.max(abs(x-np.rint(x)))<1e-9 and 2*n<65536
   pack['k%d'%i]=np.rint(x).astype('uint16')
np.savez_compressed(ev/'native44.npz',**pack)
d['adapted_cache_sha256']=d.target.map(hashes)
d.to_csv(ev/'native44_index.csv',index=False)
print('paired replay matched',len(d),len(pack))
