"""Optional. Run from evidence with raw dataset root, sealed root and fresh output folder.
Only fingerprints and counts are exported. No scripts from those folders are executed."""
from pathlib import Path
import sys,json,hashlib,ast,re
import numpy as np,pandas as pd
lab,root,out=map(Path,sys.argv[1:])
hashes=json.loads(Path('refit_inputs.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
parents=json.loads(Path('inputs/p04/p0_4_rerun_manifest_sha256.json').read_text())['corrected_parent_mapping']
M=np.load('modules.npz')
cols={'AEEEM':('ck_oo_numberOfLinesOfCode','class'),'NASA':('LOC_TOTAL','Defective'),'RELINK':('CountLineCode','De0ec1ive'),'SOFTLAB':('total_loc','class'),'PROMISE':('loc','bug')}
raw={f.parent.name.upper()+'/'+f.stem:f for d in lab.iterdir() if d.name.upper() in cols for f in d.glob('*.csv')}
rows=[]
for t,g in parents.items():
 p=raw[t];fam,name=t.split('/')
 assert sha(p)==hashes[p.name]
 d=pd.read_csv(p)
 loc,label=cols[fam]
 if t=='NASA/JM1':label='label'
 c={x.strip().lower():x for x in d.columns}
 loc=c[loc.lower()]
 label=next(c[a] for a in [label.lower(),*'defective de0ec1ive bug bugs defects defect is_defective label class problems'.split()] if a in c)
 a=d[label].astype(str).str.lower().str.strip()
 b=pd.to_numeric(a,errors='coerce')
 if b.notna().mean()>.9:
  b=b.fillna(0)
  rule='two' if set(b.unique())<={1,2} else 'positive'
  y=(b==2 if rule=='two' else b>0)
 else:
  rule='text'
  y=a.isin('1 1.0 true yes y buggy defective p positive bug'.split())
 l=pd.to_numeric(d[loc],errors='coerce').fillna(0)
 keep=l>0
 dropped_pos=int(y[~keep].sum());zero=int((l==0).sum());negative=int((l<0).sum());missing=int(pd.to_numeric(d[loc],errors="coerce").isna().sum())
 y=y[keep];l=l[keep]
 assert np.array_equal(l,M[t+'/ManualDown_Size'].ravel()) and np.array_equal(y,M[t+'/y'].ravel()),t
 basis='cross-family Lucene alias' if g=='apache_lucene' else 'prop series' if g=='PROMISE/prop' else 'shared base name' if g!=t else 'standalone key'
 rows.append([t,p.name,sha(p),len(l),len(d),int((~keep).sum()),int(y.sum()),dropped_pos,zero-missing,negative,missing,loc,label,rule,g,basis])
pd.DataFrame(rows,columns='target filename sha256 modules original removed positives removed_positive zero negative invalid size_column label_column coding parent basis'.split()).to_csv(out/'inputs68.csv',index=False)
print('Verified row order, size and label on',sum(r[3] for r in rows),'modules')
files=[root/'01_sealed_legacy_and_core'/d/f for d,f in [('ccfa_step1_outputs','run_ccfa_step1_all2all.py'),('ccfa_step5_redteam_hardening_outputs','run_step5b_step1_ctkcca_and_stats_audit.py')]]
files.extend(lab/'phase1_post2020_hdp'/f for f in ['hdp_post2020_cpu_algos.py','hdp_post2020_deep_algos.py'])
functions=pd.read_csv('provenance60.csv')
records=[]
for p in files:
 assert sha(p)==hashes[p.name]
 tree=ast.parse(p.read_text('utf-8-sig'))
 for r in functions[functions.file==p.name].itertuples():
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==r.function)
  assert (node.lineno,node.end_lineno)==(r.first,r.last)
  records.append([r.method,r.file,r.function,r.first,r.last,sha(p),hashlib.sha256(ast.dump(node).encode()).hexdigest()])
assert len(records)==28
pd.DataFrame(records,columns='method file function first last sha256 ast_sha256'.split()).to_csv(out/'bindings68.csv',index=False)
h=root/'03_p5_remediation/step2_holdout2'
plan=json.loads((h/'prereg_manifest.json').read_text('utf-8-sig'))
build=json.loads((h/'holdout2_build_summary.json').read_text('utf-8-sig'))
stats=json.loads((h/'eval/holdout2_eval_summary.json').read_text('utf-8-sig'))
items=[]
for key,fn in [('prereg_manifest','prereg_manifest.json'),('holdout2_pairs','holdout2_pairs.csv'),('holdout2_sources','holdout2_sources.jsonl')]:
 assert build[key+'_sha256']==sha(h/fn)==stats['verified_input_sha256'][fn]
 items.append([fn,sha(h/fn),plan['created_utc'] if key=='prereg_manifest' else ''])
for p in [h/'holdout2_build_summary.json',h/'eval/holdout2_eval_summary.json',*sorted(h.glob('*.log')),*sorted(h.glob('eval/*.log')),*sorted(h.glob('*.py')),*sorted(h.glob('eval/*.py'))]:
 time=''
 if p.suffix=='.log':
  time=re.search('Started UTC: (\\S+)',p.read_text('utf-8-sig',errors='replace'))[1]
 items.append([p.name,sha(p),time])
pd.DataFrame(items,columns=['file','sha256','local_utc']).to_csv(out/'trail68.csv',index=False)
print('Build elapsed seconds',build['elapsed_sec'])

