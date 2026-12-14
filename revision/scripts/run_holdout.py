from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
env=dict(os.environ,DUET_DATA=str(ROOT/'revision/heldout_data'),DUET_REVISION_MECHANISM_OUT=str(ROOT/'revision/raw/heldout/mechanisms'),DUET_REVISION_PIPELINE_OUT=str(ROOT/'revision/raw/heldout/pipeline'))
for name in ['Wine-split','BreastCancer-split','FashionMNIST-test','WikiCS']:
 for script,args in [('mechanisms.py',['--modes','base']),('pipeline_controls.py',['--method','coem']),('pipeline_controls.py',['--method','cvsp'])]:
  with open(ROOT/'revision/logs'/f'heldout_{name}_{script}.log','w') as f:
   r=subprocess.run([sys.executable,str(Path(__file__).with_name(script)),'--data',name]+args,env=env,stdout=f,stderr=subprocess.STDOUT)
  print(name,script,args,r.returncode,flush=True)
