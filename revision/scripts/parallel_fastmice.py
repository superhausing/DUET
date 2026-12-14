"""Four independent CPU jobs; each dataset owns its checkpoints and temporary MAT files."""
from pathlib import Path
import concurrent.futures,subprocess,sys,json
ROOT=Path(__file__).resolve().parents[2]
names=['BBCSport','Dermatology','Wikipedia','Handwritten','BDGP','Cora','CiteSeer']
names += [p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json')) if p.stem not in names]
def run(name):
 with open(ROOT/'revision/logs'/f'pipeline_fastmice_{name}.log','a') as log:
  p=subprocess.run([sys.executable,str(Path(__file__).with_name('pipeline_controls.py')),'--data',name,'--method','fastmice'],stdout=log,stderr=subprocess.STDOUT)
 return name,p.returncode
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for future in concurrent.futures.as_completed([pool.submit(run,n) for n in names]):print(future.result(),flush=True)
