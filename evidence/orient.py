"""Run from evidence: python -B orient.py RAW_ROOT WORK_DIR"""
import os,sys,hashlib,runpy
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
raw,out=map(Path,sys.argv[1:])
alg=raw/'phase1_post2020_hdp'
sys.path.insert(0,str(alg))
from hdp_post2020_cpu_algos import CPU_ALGO_REGISTRY
from hdp_post2020_deep_algos import DEEP_ALGO_REGISTRY
import torch
torch.set_num_threads(1)
s=runpy.run_path('hdp/loader.py')
m=np.load('modules.npz')
audit=pd.read_csv('features_check.csv').set_index('target')
rows=[]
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
 x=x.to_numpy(float)
 group=np.unique(x,axis=0,return_inverse=True)[1].ravel()
 i,j=next(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(x,y,group))
 assert not set(group[i])&set(group[j])
 if min(len(set(y[i])),len(set(y[j])))<2:
  print('skip',k,flush=True);continue
 for method in ['LR','HDP_ENTL_2023','HDP_HDA_2018','HDP_JIFA_2024','HDP_KSETE_2021']:
  if method=='LR':
   z=StandardScaler().fit(x[i])
   clf=LogisticRegression(max_iter=2000,random_state=42,class_weight='balanced').fit(z.transform(x[i]),y[i])
   pred=clf.predict_proba(z.transform(x[j]))[:,list(clf.classes_).index(1)];fb=False
  elif method in CPU_ALGO_REGISTRY:pred,fb=CPU_ALGO_REGISTRY[method](x[i],y[i],x[j],seed=42)
  else:pred,fb=DEEP_ALGO_REGISTRY[method](x[i],y[i],x[j],seed=42,device='cpu')
  assert np.isfinite(pred).all()
  rows.extend((k,method,int(q),int(y[q]),float(v),int(fb)) for q,v in zip(j,pred,strict=True))
 print(k,len(j),flush=True)
pd.DataFrame(rows,columns='target method idx y score fallback'.split()).to_csv(out/'direction_scores.csv',index=False)
