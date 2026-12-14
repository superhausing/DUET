from pathlib import Path
import sys,json,subprocess,time
ROOT=Path(__file__).resolve().parents[2]
names=['MSRCv1','BBCSport','Dermatology','Wikipedia','Handwritten','BDGP','Cora','CiteSeer']
allnames=sorted(p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json'))
names+= [n for n in allnames if n not in names]
methods=sys.argv[1:] or ['coem','cvsp','scmvc']
for method in methods:
 for name in names:
  if (ROOT/'revision/raw/pipeline'/method/name/'summary.json').exists():
   print(method,name,'reused complete result',flush=True);continue
  with open(ROOT/'revision/logs'/f'pipeline_{method}_{name}.log','a') as log:
   p=subprocess.run([sys.executable,str(Path(__file__).with_name('pipeline_controls.py')),'--data',name,'--method',method],stdout=log,stderr=subprocess.STDOUT)
  print(method,name,p.returncode,flush=True)
