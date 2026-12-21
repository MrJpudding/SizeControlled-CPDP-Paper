"""Optional external check. Run from a new workspace: python -B inspect60.py RAW SEALED.
The two paths are those used by expanded_refit.py. Copy the two resulting CSVs to evidence/."""
from expanded_refit import *
import ast
ev=Path(__file__).resolve().parent
raw,seal=map(Path,sys.argv[1:])
files=[seal/CORE/'run_ccfa_step1_all2all.py',seal/FIVE/'run_step5b_step1_ctkcca_and_stats_audit.py']+[raw/PHASE/f'hdp_post2020_{k}_algos.py' for k in ['cpu','deep']]
hashes=json.loads((ev/'refit_inputs.json').read_text())
assert all(digest(p)==hashes[p.name] for p in files)
s=load_module('step1_readonly',files[0]);s.BASE_DIR=raw
rawfiles=[p for family in s.FAMILIES for p in (raw/family).glob('*.csv')]
assert len(rawfiles)==75 and all(digest(p)==hashes[p.name] for p in rawfiles)
ds,_,_,_,_=s.load_all_datasets()
rows=[]
for g in ds:
 key='/'.join(dataset_key(g));cols=g['feat_cols']
 classes=sorted(set(s.CONSTRUCT_ORDER)&{s.classify_metric_construct(f) for f in cols})
 cc=s.detect_complexity_col(cols)
 sc,r=s.clami_scores(g['X_rank'])
 rows.append([key,'|'.join(classes),cc or cols[0],int(cc is None),r,len(cols)])
pd.DataFrame(rows,columns='target constructs complexity first_feature clami_relaxations features'.split()).to_csv('direct60.csv',index=False)
trace=[]
for p in files:
 for f in ast.parse(p.read_text('utf-8-sig')).body:
  if isinstance(f,ast.FunctionDef):
   trace.append([p.name,f.name,f.lineno,f.end_lineno,hashes[p.name]])
pd.DataFrame(trace,columns='file function first last sha256'.split()).to_csv('functions60.csv',index=False)
assert all(digest(p)==hashes[p.name] for p in files+rawfiles)
print('checked',len(ds),'datasets',sum(x[3] for x in rows),'complexity substitutions',sum(x[4]>0 for x in rows),'CLAMI relaxations')

