"""Retry only resource-limit failures once, after the fitting queues are idle."""
from pathlib import Path
import os,sys,time,json,subprocess,shutil
from finalize_after_fits import ROOT,R,active
while active():time.sleep(15)
attempts=[]
for folder in ['pipeline','noise_pipeline','cvsp_matched_budgets']:
 for d in sorted({p.parent for p in (R/'raw'/folder).rglob('*.error.json')}):
  if (d/'summary.json').exists():continue
  errors=list(d.glob('*.error.json'))
  if not any(any(token in p.read_text().lower() for token in ['timeout','budget','out of memory']) for p in errors):continue
  history=ROOT/'implementation_history/resource_limit_retries'/str(time.time_ns())/folder/d.parent.name/d.name
  history.mkdir(parents=True)
  for p in errors:shutil.move(p,history/p.name)
  env=dict(os.environ)
  if folder=='cvsp_matched_budgets':
   cmd=[sys.executable,str(R/'scripts/cvsp_matched_budgets.py'),'--data',d.name]
  else:
   cmd=[sys.executable,str(R/'scripts/pipeline_controls.py'),'--method',d.parent.name,'--data',d.name]
   if folder=='noise_pipeline':env.update(DUET_DATA=str(R/'noise_data'),DUET_REVISION_PIPELINE_OUT=str(R/'raw/noise_pipeline'))
  policy=dict(reason='One retry after all other registered fitting workers have exited.',
              settings='Identical inputs, seeds, model constants and 900-second per-fit limit.',
              selection='Completed scores are never replaced or selected.',command=cmd)
  (history/'RETRY.json').write_text(json.dumps(policy,indent=2)+'\n')
  start=time.time()
  with (R/'logs'/f'quiet_retry_{folder}_{d.parent.name}_{d.name}.log').open('w') as log:
   p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  attempts.append(dict(condition=str(d.relative_to(ROOT)),returncode=p.returncode,
                       completed=(d/'summary.json').exists(),seconds=time.time()-start,history=str(history.relative_to(ROOT))))
  print(attempts[-1],flush=True)
(R/'docs/low_load_retry_results.json').write_text(json.dumps(dict(attempts=attempts,policy='one identical-setting retry for resource-limit failures only'),indent=2)+'\n')
