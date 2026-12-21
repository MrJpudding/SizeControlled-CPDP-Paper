"""Usage: python seal63.py ROOT PHASE3 OUT before|after"""
from pathlib import Path
import hashlib,json,sys
root,third,out=map(Path,sys.argv[1:4])
step=sys.argv[4]
assert step in ('before','after')
assert out.resolve().is_relative_to(root.resolve())==False
out.mkdir(exist_ok=True)
folders=[root/k for k in ('01_sealed_legacy_and_core','02_sealed_p4_extensions','03_p5_remediation','04_phase2_modern_encoders_outputs','06_phase4_modern_lora_outputs','phase2_modern_encoders')]+sorted(root.glob('05_phase3_*'))+[third]
assert all(f.is_dir() for f in folders)
data={}
for folder in folders:
 for p in sorted(folder.rglob('*')):
  if p.is_file():
   with p.open('rb') as h:data[folder.name+'/'+p.relative_to(folder).as_posix()]=hashlib.file_digest(h,'sha256').hexdigest()
 print(folder.name,len(data),flush=True)
with (out/(step+'.json')).open('x') as h:json.dump(data,h,indent=1,sort_keys=True)
if step=='after':
 before=json.loads((out/'before.json').read_text())
 changes=[k for k in before.keys()|data.keys() if before.get(k)!=data.get(k)]
 (out/'seal.json').write_text(json.dumps(dict(files=len(data),changes=changes),indent=1))
 assert not changes,changes

