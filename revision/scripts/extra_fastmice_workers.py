"""Use two spare CPU cores for the same registered FastMICE tasks, in reverse order.
File locks serialize any overlap with the primary queue; no duplicate fits.
"""
from pathlib import Path
import sys,subprocess,concurrent.futures
ROOT=Path(__file__).resolve().parents[2]
def run(name):
 d=ROOT/'revision/raw/pipeline/fastmice'/name
 if (d/'summary.json').exists() or list(d.glob('*.error.json')):return name,'already complete/attempted'
 with open(ROOT/'revision/logs'/f'pipeline_fastmice_{name}.log','a') as f:
  r=subprocess.run([sys.executable,str(Path(__file__).with_name('pipeline_controls.py')),'--data',name,'--method','fastmice'],stdout=f,stderr=subprocess.STDOUT)
 return name,r.returncode
with concurrent.futures.ThreadPoolExecutor(2) as pool:
 for r in pool.map(run,[p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json'),reverse=True)]):print(r,flush=True)
