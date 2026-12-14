"""Rebuild and validate a stable snapshot after all registered fitting workers exit.

This prepares reviewable artifacts only. Archive creation remains a separate step
after checking coverage and the rendered PDFs.
"""
from pathlib import Path
import os,sys,time,json,subprocess
import psutil
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision'
FITS={'run_mechanism_queue.py','mechanisms.py','run_pipeline_queue.py','pipeline_controls.py',
      'extra_scmvc_workers.py','parallel_fastmice.py','extra_fastmice_workers.py',
      'parallel_native_fastmice.py','native_fastmice.py','parallel_cvsp_budgets.py',
      'cvsp_matched_budgets.py','mvcan_noise.py','mvcan_noise_extension.py',
      'noise_same_pipeline.py','compression_control.py','compression_stability.py',
      'retry_comic_known_k.py','comic_known_k_control.py','prefill_cvsp_checkpoints.py',
      'retry_pipeline_limits.py','parallel_scmvc_seed_tail.py','scmvc_budget_completion.py',
      'scmvc_budget_future_seeds.py'}
state=dict(status='waiting for registered fits',stages=[])
def write():
 state['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
 p=R/'FINALIZATION.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(p)
def active():
 rows=[]
 for p in psutil.process_iter(['name','cmdline']):
  if not (p.info['name'] or '').startswith('python') or p.pid==os.getpid():continue
  args=p.info['cmdline'] or []
  scripts=[Path(a).name for a in args if Path(a).name in FITS]
  if scripts:rows.append(dict(pid=p.pid,scripts=scripts))
 return rows
if __name__=='__main__':
 while True:
  state['active_fitting_workers']=active();write()
  if not state['active_fitting_workers']:
   time.sleep(5)
   if not active():break
  time.sleep(15)
 commands=[('provenance',[sys.executable,str(R/'scripts/export_provenance.py')]),
           ('summaries',[sys.executable,str(ROOT/'run_revision.py'),'summaries']),
           ('verification',[sys.executable,str(ROOT/'run_revision.py'),'verify']),
           ('pdf',['make','-C',str(ROOT/'DUET_supplement/DUET_TPAMI_paper'),'pdf']),
           ('portability',[sys.executable,str(R/'scripts/portable_smoke.py')])]
 for name,cmd in commands:
  state['status']='running '+name;write();start=time.time()
  with (R/'logs'/f'final_{name}.log').open('w') as log:
   p=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  state['stages'].append(dict(stage=name,returncode=p.returncode,seconds=time.time()-start));write()
  if p.returncode:
   state['status']='needs correction';write();raise SystemExit(p.returncode)
 state['status']='artifacts rebuilt; coverage and PDF review required before packaging';write()
 print(json.dumps(state,indent=2),flush=True)
