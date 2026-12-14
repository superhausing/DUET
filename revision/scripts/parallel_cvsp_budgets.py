"""Resume remaining CVSP budget cells in two isolated dataset processes.

The optional takeover occurs only after MVCAN releases its GPU slot. Existing
complete checkpoints are validated and retained; an interrupted partial ZIP is
archived and the corresponding single fit is rerun with its original seed.
"""
from pathlib import Path
import argparse,concurrent.futures,json,subprocess,sys,time,shutil
import numpy as np
import psutil
from queue_dependency import wait_for_process

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';OUT=R/'raw/cvsp_matched_budgets'
SCRIPT=Path(__file__).with_name('cvsp_matched_budgets.py')

def run(name):
 if (OUT/name/'summary.json').exists():return name,'complete'
 with (R/'logs'/f'cvsp_budgets_{name}.log').open('a') as log:
  p=subprocess.run([sys.executable,str(SCRIPT),'--data',name],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
 print(name,p.returncode,flush=True)
 return name,p.returncode

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);ap.add_argument('--take-over-pid',type=int)
 ap.add_argument('--workers',type=int,default=2);a=ap.parse_args();assert 1<=a.workers<=2
 wait_for_process(a.after_pid,'mvcan_noise_extension.py')
 transition=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),workers=a.workers,
                 reason='MVCAN worker released its GPU slot; reuse it for the remaining registered CVSP budget cells.',
                 parameters_changed=False,validated_checkpoints=0,interrupted_partial_files=[])
 if a.take_over_pid and psutil.pid_exists(a.take_over_pid):
  p=psutil.Process(a.take_over_pid)
  if any(Path(arg).name=='cvsp_matched_budgets.py' for arg in p.cmdline()):
   transition['replaced_pid']=p.pid;p.terminate()
   try:p.wait(timeout=30)
   except psutil.TimeoutExpired:raise RuntimeError('Original CVSP worker did not exit; no parallel replacement started.')
 for path in sorted(OUT.glob('*/b*_s*.npz')):
  if '.tmp.' in path.name:continue
  try:
   with np.load(path) as z:
    assert z['U'].ndim==2 and z['L'].shape==(len(z['U']),)
    assert np.isfinite(z['U']).all() and np.isfinite(z['L']).all()
    assert np.isfinite(float(z['elapsed']))
   transition['validated_checkpoints']+=1
  except Exception as exc:
   dest=ROOT/'implementation_history/cvsp_interrupted'/str(time.time_ns())/path.parent.name
   dest.mkdir(parents=True);shutil.move(path,dest/path.name)
   transition['interrupted_partial_files'].append(dict(file=str(path.relative_to(ROOT)),error=repr(exc)))
 (R/'docs/cvsp_parallel_transition.json').write_text(json.dumps(transition,indent=2))
 source=ROOT/'DUET_results/raw/main'
 def remaining_cost(p):
  data=json.loads(p.read_text());count=len(list((OUT/p.stem).glob('b*_s*.npz')))
  return data.get('time',data.get('t',0))*max(0,80-count)/80
 names=[p.stem for p in sorted(source.glob('*.json'),key=remaining_cost,reverse=True)]
 with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
  for result in pool.map(run,names):print('queue',result,flush=True)
