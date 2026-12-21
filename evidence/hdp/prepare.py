from pathlib import Path
import pandas as pd,numpy as np,runpy,sys,hashlib
raw,ev,out=map(Path,sys.argv[1:4])
out.mkdir(exist_ok=True)
s=runpy.run_path(str(Path(__file__).with_name('loader.py')))
m=np.load(ev/'modules.npz')
audit=pd.read_csv(ev/'features_check.csv').set_index('target')
ids=np.load(ev/'feature_groups.npz')
for k,row in audit.iterrows():
 fam,pr=k.split('/')
 path=raw/fam/(pr+'.csv')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
 f=pd.read_csv(path)
 l,b,_=s['resolve_loc_bug_columns'](fam,f.columns,pr)
 f,b,_=s['maybe_repair_nasa_jm1_headers'](f,fam,pr,b)
 l,b,_=s['resolve_loc_bug_columns'](fam,f.columns,pr)
 name=s['detect_name_col'](f,l,b)
 y=s['parse_binary_label'](f[b])
 loc=pd.to_numeric(f[l],errors='coerce').fillna(0.).to_numpy(float)
 ok=loc>0
 f=f.loc[ok].reset_index(drop=True);loc,y=loc[ok],y[ok]
 assert np.array_equal(m[k+'/y'].ravel(),y) and np.array_equal(m[k+'/ManualDown_Size'].ravel(),loc)
 x,cols=s['extract_clean_features'](f,l,b,name)
 assert np.array_equal(np.unique(np.column_stack((loc,x.to_numpy(float))),axis=0,return_inverse=True)[1].ravel(),ids[k])
 with (out/(k.replace('/','__')+'.arff')).open('w',encoding='ascii') as a:
  print('@relation HDP',file=a)
  for j in range(len(cols)):print('@attribute m%d numeric'%j,file=a)
  print('@attribute class {buggy,clean}\n@data',file=a)
  x=x.copy();x['class']=np.where(y==1,'buggy','clean')
  x.to_csv(a,index=False,header=False)
d=pd.read_csv(ev/'ks_edges42.csv')
p=pd.read_csv(ev/'eligibility.csv').set_index('target').parent
assert set(zip(d.source,d.target))=={(i,j) for i in p.index for j in p.index if i.split('/')[0]!=j.split('/')[0] and p[i]!=p[j]}
assert len(d)==2916
d[['source','target']].to_csv(out/'edges.csv',index=False,header=False)
