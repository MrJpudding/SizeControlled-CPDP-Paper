from pathlib import Path
import os,subprocess as sp,sys,json,hashlib
import argparse
parser=argparse.ArgumentParser(description="Rebuild the shared-prefix diagnostic in a new private work area. Use the primary CUDA interpreter.")
for name in ('work','p2','corpus','jina','qwen','hfhome'):
 parser.add_argument('--'+name,required=True,type=Path)
a=parser.parse_args()
ev=Path(__file__).resolve().parent
w=a.work.resolve()
assert not w.is_relative_to(ev.parent)
w.mkdir(parents=True,exist_ok=False)
p=a.p2.resolve()
d=a.corpus.resolve()
exe=Path(sys.executable)
j='jina_code_v2';q='qwen25_coder_1_5b'
models={j:a.jina.resolve(),q:a.qwen.resolve()}
cache=a.hfhome.resolve()
def run(stage,m,script,*args):
 mark=w/(stage+'.ok')
 if mark.exists():return
 env=dict(os.environ,HF_HOME=str(cache),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',PYTHONPATH=str(p/'runtime') if m==j else '')
 print(stage,flush=True)
 sp.run([exe,'-u','-B',ev/('budget53_'+script+'.py'),*args],cwd=ev,env=env,check=True)
 mark.write_text('success')
def opts(m):return ['--model',m,'--hdp-dir',d,'--model-dir',models[m],'--hf-home',cache]
cand=['--cand-jina',w/'j.json','--cand-qwen',w/'q.json']
for m,v in [(j,'j'),(q,'q')]: run('candidate'+v,m,'budget','candidate',*opts(m),'--p2-dir',p,'--out-json',w/(v+'.json'))
run('merge',None,'budget','merge-cutoffs',*cand,'--out-json',w/'cuts.json')
for m,v in [(j,'j'),(q,'q')]: run('verify'+v,m,'budget','verify',*opts(m),'--cutoffs-json',w/'cuts.json','--out-json',w/(v+'v.json'))
shared=w/'shared_prefixes_local.json'
run('finalize',None,'budget','finalize',*cand,'--ver-jina',w/'jv.json','--ver-qwen',w/'qv.json','--out-local-json',shared,'--out-dir',w)
smoke=w/'budget53_smoke_summary.json'
for mode in ('smoke','full'):
 for m in models:
  if mode=='full': assert all(t['passed_gate'] and t['peak_reserved_gib']*1024**3<=6200000000 for t in json.loads(smoke.read_text())['models'].values())
  run(mode+m,m,'encode','--mode',mode,*opts(m),'--local-shared-json',shared,'--local-work-dir',w,'--smoke-summary-out',smoke)
import shutil
for inp in ('budget53_protocol.txt','ablation51_pairs.csv'):
 shutil.copyfile(ev/inp,w/inp)
run('train',None,'train','--hdp-dir',d,'--local-work-dir',w,'--out-dir',w)
