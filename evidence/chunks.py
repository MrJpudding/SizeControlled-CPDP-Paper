"""Run from evidence with work directory outside distribution."""
from pathlib import Path
import sys,hashlib,json
import numpy as np, torch
from budget53_budget import read_corpora
from budget53_encode import load_model_and_tokenizer,MODEL_DIMS
mode,m,modeldir,root,work=sys.argv[1:]
w=Path(work)
torch.set_num_threads(1)
panels,texts=read_corpora(Path(root))
if mode=='full':
 for key in MODEL_DIMS:
  sm=json.loads((w/(key+'_smoke.json')).read_text())
  assert sm['n']==16 and sm['peak']<=6200000000 and sm['finite']
else:assert mode=='smoke'
model,tok,device,causal,env=load_model_and_tokenizer(m,Path(modeldir),w/'hf_cache')
torch.cuda.reset_peak_memory_stats()
limit=1024-tok.num_special_tokens_to_add(pair=False)
def digest(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
@torch.no_grad()
def encode(text):
 ids=tok.encode(text,add_special_tokens=False,truncation=False)
 assert len(ids)>0
 counts=[];mean=[];maxi=[];replay=[]
 for i in range(0,len(ids),limit):
  part=ids[i:i+limit]
  if limit==1024:
   assert ids==tok.encode(text,add_special_tokens=True,truncation=False) if i==0 else True
   seq=part
  else:seq=tok.build_inputs_with_special_tokens(part)
  assert len(seq)<=1024 and len(seq)-len(part)==1024-limit
  assert any(seq[j:j+len(part)]==part for j in range(len(seq)-len(part)+1))
  replay.extend(part)
  x=torch.tensor([seq],device=device)
  batch=dict(input_ids=x,attention_mask=torch.ones_like(x))
  if causal:batch['use_cache']=False
  h=model(**batch).last_hidden_state[0].float()
  counts.append(len(seq));mean.append(h.sum(0));maxi.append(h.amax(0))
 assert ids==replay
 first=torch.cat((mean[0]/counts[0],maxi[0]))
 allv=torch.cat((torch.stack(mean).sum(0)/sum(counts),torch.stack(maxi).amax(0)))
 a=torch.stack((first,allv)).cpu().numpy()
 assert a.shape==(2,MODEL_DIMS[m]) and np.isfinite(a).all()
 if len(counts)==1:assert np.array_equal(a[0],a[1])
 return a,[len(ids),len(counts),sum(counts),digest(ids),hashlib.sha256(text.encode()).hexdigest()]
rows=[]
out=w/m;out.mkdir(exist_ok=True)
for k,p in panels.items():
 if mode=='smoke' and k!='dev21':continue
 for side in ('buggy','clean'):
  for j,pid in enumerate(p.index):
   if mode=='smoke' and j>=8:break
   text=texts[k][str(pid)+'::'+side]
   path=out/f'{k}_{side}_{j}.npz'
   if mode=='full' and path.exists():
    with np.load(path) as f:
     a=f['a'];info=json.loads(str(f['info']))
     assert str(f['pid'])==str(pid) and info[-1]==hashlib.sha256(text.encode()).hexdigest() and np.isfinite(a).all()
   else:
    a,info=encode(text)
    if mode=='full':
     tmp=path.with_suffix('.tmp.npz');np.savez(tmp,a=a,info=json.dumps(info),pid=pid);tmp.replace(path)
   rows.append([k,side,j,str(pid),*info])
   if len(rows)%50==0:print(m,len(rows),flush=True)
assert len(rows)==(16 if mode=='smoke' else 880)
result=dict(env=env,n=len(rows),peak=torch.cuda.max_memory_reserved(),finite=True,payload=limit,records=rows)
assert result['peak']<=6200000000
(w/(m+'_'+mode+'.json')).write_text(json.dumps(result))
print(mode,m,len(rows),result['peak'],flush=True)
