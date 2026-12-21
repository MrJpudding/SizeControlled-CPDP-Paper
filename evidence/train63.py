"""External GPU rebuild. python -B train63.py ROOT PHASE2 OUT. See README."""
from pathlib import Path
import sys,json,os,hashlib,importlib.util,gc
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import torch,numpy as np
root,p2,out=[Path(x).resolve() for x in sys.argv[1:]]
assert (out/'before.json').is_file() and not out.is_relative_to(root)
prev=root/'06_phase4_modern_lora_outputs'
manifest=json.loads((prev/'manifest_sha256.json').read_text())
def digest(path):
 with path.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def verified(key):
 path=prev/key
 assert digest(path)==manifest[key]
 return path
spec=importlib.util.spec_from_file_location('frozen_reference',verified('train_phase4.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.OUT=out
slot='jina_code_v2'
m.SPECS[slot]=(str(p2/'models/jina'),*m.SPECS[slot][1:])
assert torch.cuda.get_device_capability()==(7,5)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
loader=m.get_loader()
def dump(name,x):m.write_json(out/(name+'.json'),x)
def prep(text):
 records,lengths=m.tokenize(text,tok,2048)
 return records,lengths
tok=m.load_tokenizer(slot)
frame,text=m.modern(loader)
records,lengths=prep(text)
(out/'checkpoints').mkdir(exist_ok=True)
original=m.build
def frozen(slot):
 model,modules=original(slot)
 assert model.encoder.config.hidden_dropout_prob==model.encoder.config.attention_probs_dropout_prob==0
 model.encoder.requires_grad_(False)
 model.encoder.disable_input_require_grads()
 assert not any(p.requires_grad for p in model.encoder.parameters())
 assert all(torch.count_nonzero(p).item()==0 for k,p in model.encoder.named_parameters() if k.endswith('.b.weight'))
 return model,[]
m.build=frozen
orig_update=m.update
def step(*a,**kw):
 kw['verify_adapter_gradient']=False
 assert len(a[7])==2
 return orig_update(*a,**kw)
m.update=step
conds=['lora_base','lora_rp']
for cond in conds:
 result=m.train(slot,cond,42,True,frame,records,lengths)
 dump('smoke_'+cond,result)
 assert result['pass'] and result['trainable']==1537
 print('smoke passed',cond,result['peak_allocated_bytes'],flush=True)
 torch.cuda.empty_cache()
# A zero adapter makes its dropout immaterial. Cache only the input to the head.
def pool(model,records):
 data={}
 def observe(layer,args):data['x']=args[0].detach()
 handle=model.head.register_forward_pre_hook(observe)
 model.eval()
 cache={}
 with torch.no_grad():
  for i,k in enumerate(records):
   m.score(model,records,k)
   cache[k]=data['x'].clone()
   assert torch.isfinite(cache[k]).all()
   if i%50==0:print('features',i,len(records),flush=True)
 handle.remove()
 return cache
model,_=frozen(slot)
cache=pool(model,records)
model.train()
with torch.no_grad():
 for k in list(records)[:8]:
  torch.testing.assert_close(m.score(model,records,k),model.head(cache[k]).flatten(),rtol=0,atol=0)
del model
torch.cuda.empty_cache()
original_score=m.score
def score(model,records,pid):return model.head(cache[pid]).flatten()
m.score=score
summary=[]
for cond in conds:
 for seed in m.SEEDS:
  stem=f'{slot}_{cond}_{seed}'
  old=json.loads(verified('train_'+stem+'.json').read_text())
  assert old['checkpoint_sha256']==digest(verified('checkpoints/'+stem+'.pt'))
  x=m.train(slot,cond,seed,False,frame,records,lengths)
  for key in ('train_pair_ids','dev_pair_ids','train_repos','dev_repos','seed','max_len','torch_version','early_stop_patience'):
   assert x[key]==old[key],key
  assert len(x['train_repos'])==17 and len(x['dev_repos'])==4
  assert not set(x['train_repos'])&set(x['dev_repos'])
  assert x['trainable']==1537 and all(not h['skipped_updates'] for h in x['history']+old['history'])
  assert abs(x['initial_dev_objective']-old['initial_dev_objective'])<1e-6,(stem,x['initial_dev_objective'],old['initial_dev_objective'])
  dump('frozen_'+stem,x)
  summary.append(dict(seed=seed,condition=cond,train=x['train_repos'],dev=x['dev_repos'],train_pairs=x['train_pair_ids'],dev_pairs=x['dev_pair_ids'],frozen_hash=x['checkpoint_sha256'],lora_hash=old['checkpoint_sha256'],frozen_epoch=x['best_epoch'],lora_epoch=old['best_epoch'],frozen_history=x['history'],lora_history=old['history'],initial=[x['initial_dev_objective'],old['initial_dev_objective']]))
  print('locked',stem,x['best_epoch'],flush=True)
  gc.collect();torch.cuda.empty_cache()
assert len(summary)==6
dump('locked',summary)
lock=digest(out/'locked.json')
print('all six frozen fits locked',lock,flush=True)
m.score=original_score
external=m.holdouts(loader)
assert not set(frame.repo)&set.union(*(set(v[0].repo) for v in external.values()))
assert set(external['holdout1'][0].repo).isdisjoint(external['holdout2'][0].repo)
model,_=frozen(slot)
result={}
for tag,(test,txt) in external.items():
 rec,lens=prep(txt)
 emb=pool(model,rec)
 ids=list(test.index)
 result[tag+'_ids']=np.array(ids,dtype=str)
 result[tag+'_tokens']=np.array([lens[k] for k in ids])
 for x in summary:
  stem=f"{slot}_{x['condition']}_{x['seed']}"
  ckpt=out/'checkpoints'/(stem+'.pt')
  assert digest(ckpt)==x['frozen_hash']
  m.restore(model,ckpt)
  with torch.no_grad():z=torch.stack([model.head(emb[k]).flatten() for k in ids]).cpu().numpy()
  assert np.isfinite(z).all()
  with np.load(verified('inference/'+stem+'.npz')) as old:
   assert np.array_equal(ids,old[tag+'_ids']) and np.array_equal(result[tag+'_tokens'],old[tag+'_token_lengths'])
   result[tag+'_lora_'+stem]=old[tag+'_scores']
  result[tag+'_frozen_'+stem]=z
assert lock==digest(out/'locked.json')
np.savez_compressed(out/'scores63.npz',**result)
dump('audit',dict(lock=lock,training_code=manifest['train_phase4.py'],loader=digest(m.LOADER),weights=digest(p2/'models/jina/model.safetensors'),tokens=digest(p2/'models/jina/tokenizer.json'),scores=digest(out/'scores63.npz'),torch=torch.__version__,gpu=torch.cuda.get_device_name(),precision='FP16 backbone, FP32 head',max_len=2048))
print('DONE',flush=True)

