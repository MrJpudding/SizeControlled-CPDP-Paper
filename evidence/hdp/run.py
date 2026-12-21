import subprocess as sp,sys,os
from pathlib import Path
cp=os.pathsep.join(['.','../native_classes','../native_lib/*'])
jobs=[]
for i in range(2):
 with open(f'run{i}.log','wb') as f:
  jobs.append(sp.Popen([sys.argv[1],'-Xmx700m','-XX:+UseSerialGC','-cp',cp,'Native44',f'run{i}',str(i),'2'],stdout=f,stderr=sp.STDOUT))
print([j.wait() for j in jobs])
