from pathlib import Path
import sys,json,hashlib,os
import numpy as np
from transformers import AutoTokenizer
from budget53_budget import read_corpora
m,modeldir,root,work=sys.argv[1:]
tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
w=Path(work)
panels,source=read_corpora(Path(root))
md=json.loads((w/(m+'_full.json')).read_text())
records=md['records']
assert len(records)==880
seen=set()
for k,side,j,pid,n,nw,total,dig,sha in records:
 assert str(panels[k].index[j])==pid
 text=source[k][pid+'::'+side]
 assert hashlib.sha256(text.encode('utf8')).hexdigest()==sha
 ids=tokenizer(text,add_special_tokens=False,truncation=False,verbose=False)['input_ids']
 assert len(ids)==n and hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).hexdigest()==dig
 payload=1024-tokenizer.num_special_tokens_to_add(pair=False)
 assert n<=nw*payload and n>(nw-1)*payload and total==n+nw*(1024-payload)
 with np.load(w/m/f'{k}_{side}_{j}.npz') as a:
  assert list(json.loads(str(a['info'])))==[n,nw,total,dig,sha] and str(a['pid'])==pid
  assert np.isfinite(a['a']).all() and (nw>1 or np.array_equal(a['a'][0],a['a'][1]))
 seen.add((k,side,j))
assert len(seen)==880
print(m,'880 streams verified',sum(t[4] for t in records),'tokens',sum(t[5] for t in records),'windows',flush=True)
