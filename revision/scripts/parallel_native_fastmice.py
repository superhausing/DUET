"""Two independent workers for identical registered native-input FastMICE fits."""
from pathlib import Path
import sys,subprocess,concurrent.futures
ROOT=Path(__file__).resolve().parents[2]
def run(name):
 d=ROOT/'revision/raw/fastmice_native_openblas'/name
 if (d/'summary.json').exists():return name,'complete'
 if list(d.glob('*.error.json')):return name,'recorded failure, inspect separately'
 with open(ROOT/'revision/logs'/f'native_fastmice_{name}.log','a') as f:r=subprocess.run([sys.executable,str(Path(__file__).with_name('native_fastmice.py')),'--data',name],stdout=f,stderr=subprocess.STDOUT)
 return name,r.returncode
if __name__=='__main__':
 names=[p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json'))]
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  for r in pool.map(run,names):print(r,flush=True)
