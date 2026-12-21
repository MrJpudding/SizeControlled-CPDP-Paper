"""Optional local forward-pass replay. Supply the two original source files, score ledger, and model snapshot."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1')
import sys,hashlib,json,time,csv,math,platform
from pathlib import Path
import torch,transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
start=time.time()
first,second,index,model=map(Path,sys.argv[1:5])
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
files=[first,second,index,*sorted(p for p in model.iterdir() if p.is_file()),Path(__file__)]
run=dict(hashes={p.name:sha(p) for p in files},model=model.name,torch=torch.__version__,transformers=transformers.__version__,device=torch.cuda.get_device_name(),python=platform.python_version())
assert model.name=='df3ce67c0e24480f20468b6ef2894622d69eb73b'
assert run['hashes']['model.safetensors']=='535485b26038ac24f4e8a86e1a73ed417d8992e3192f6305b7fcc4fb92efa210'
torch.manual_seed(42)
t=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
enc=lambda s:t.encode(s,add_special_tokens=False)
A,B=enc(' A'),enc(' B')
assert len(A)==len(B)==1 and A!=B
intro=['Exactly one of the two files contains a defect.','Either, both, or neither of the two files may contain a defect.']
ask='\n\nWhich file is more likely to contain a defect? Choose A or B.\nAnswer:'
run.update(answer_ids=A+B,intro=intro,question=ask)
with index.open(encoding='utf-8-sig') as f:refs={r['pair_id']:r for r in csv.DictReader(f) if r['cohort'] in ['H1','H2']}
queue=[]
for src,tag,k1,k2,n in [(first,'H1','buggy_code_raw','clean_code_raw',80),(second,'H2','buggy_source','clean_source',160)]:
 rows=[json.loads(r) for r in src.read_text('utf-8-sig').splitlines() if r.strip()]
 assert len(rows)==n
 for r in rows:
  pid=r['pair_id']
  assert refs[pid]['repo']==r['repo'] and refs[pid]['cohort']==tag
  texts=[r[k1],r[k2]]
  assert all(s.strip() for s in texts)
  ids=[enc(s) for s in texts]
  queue.append((pid,tag,[digest(s) for s in texts],list(map(len,ids)),[x[:768] for x in ids]))
assert len(refs)==len(queue)==len({x[0] for x in queue})==240
lock=Path('locked77.json')
if lock.exists():assert json.loads(lock.read_text())==run
else:lock.write_text(json.dumps(run,indent=2),encoding='utf8')
print('inputs locked',len(queue),time.time()-start,flush=True)
net=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,attn_implementation='sdpa').eval().to('cuda')
@torch.inference_mode()
def score(prefix,x,y):
 ids=enc(prefix+'\n\nFile A:\n')+x+enc('\n\nFile B:\n')+y+enc(ask)
 last=net.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).last_hidden_state[0,-1]
 logits=net.get_output_embeddings().weight[A+B].float()@last.float()
 v=float(logits[0]-logits[1])
 assert math.isfinite(v)
 return v
out=Path('forward77.jsonl')
finished={json.loads(z)['pair_id'] for z in out.read_text('utf8').splitlines()} if out.exists() else set()
with out.open('a',encoding='utf8') as f:
 for i,(pid,tag,hashes,sizes,(x,y)) in enumerate(queue):
  if pid in finished:continue
  margins=[score(pr,a,b) for pr in intro for a,b in [(x,y),(y,x)]]
  f.write(json.dumps(dict(pair_id=pid,cohort=tag,hashes=hashes,sizes=sizes,margins=margins))+'\n');f.flush()
  if i==0 or (i+1)%20==0:print(i+1,'pairs',round(time.time()-start,1),'s',round(torch.cuda.max_memory_allocated()/2**30,3),'GiB',flush=True)
print('finished',flush=True)


