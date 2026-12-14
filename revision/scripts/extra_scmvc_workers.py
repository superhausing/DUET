"""Continue the same registered SCMVC fits once the large ANN jobs release memory."""
from pathlib import Path
import sys,subprocess,concurrent.futures,time,fcntl,json
ROOT=Path(__file__).resolve().parents[2]
import argparse
from queue_dependency import wait_for_process
ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int)
ap.add_argument('--after-main-pid',type=int)
ap.add_argument('--skip-active',action='store_true')
ap.add_argument('--workers',type=int,default=2);ap.add_argument('--order',choices=['reverse','short'],default='reverse')
a=ap.parse_args();assert 1<=a.workers<=2;wait_for_process(a.after_pid,'ann_efficiency.py')
wait_for_process(a.after_main_pid,'run_mechanism_queue.py')
def run(name):
 d=ROOT/'revision/raw/pipeline/scmvc'/name
 if (d/'summary.json').exists():return name,'complete'
 for p in d.glob('*.error.json'):
  if 'Timeout' in p.read_text() or 'budget exceeded' in p.read_text():return name,'registered budget exhausted'
 with open(ROOT/'revision/logs'/f'pipeline_scmvc_{name}.log','a') as f:
  r=subprocess.run([sys.executable,str(Path(__file__).with_name('pipeline_controls.py')),'--data',name,'--method','scmvc'],stdout=f,stderr=subprocess.STDOUT)
 return name,r.returncode
files=list((ROOT/'DUET_results/raw/main').glob('*.json'))
if a.skip_active:
 import psutil
 active=set()
 for p in psutil.process_iter(['cmdline']):
  args=p.info['cmdline'] or []
  if any(Path(arg).name=='pipeline_controls.py' for arg in args) and '--method' in args and args[args.index('--method')+1]=='scmvc' and '--data' in args:
   active.add(args[args.index('--data')+1])
 files=[p for p in files if p.stem not in active]
 print('Existing fits retained in their current workers:',sorted(active),flush=True)
if a.order=='short':files.sort(key=lambda p:json.loads(p.read_text()).get('time',json.loads(p.read_text()).get('t',0)))
else:files.sort(reverse=True)
with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
 for r in pool.map(run,[p.stem for p in files]):print(r,flush=True)
