from pathlib import Path
import subprocess,os,sys,json
ROOT=Path(__file__).resolve().parents[2];env=dict(os.environ,DUET_DATA=str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
# Three global anchor blocks on a prespecified six-domain subset.
for name in ['BBCSport','Cora','Wikipedia','Dermatology','CCV','MSRCv1']:
 for offset in [100,200]:
  with open(ROOT/'revision/logs'/f'global_seed_{name}_{offset}.log','a') as f:
   subprocess.run([sys.executable,str(Path(__file__).with_name('mechanisms.py')),'--data',name,'--offset',str(offset),'--modes','base'],env=env,stdout=f,stderr=subprocess.STDOUT)
# CPU results use the same dedicated full-pipeline recorder as the release entry point.
subprocess.run([sys.executable,str(Path(__file__).with_name('cpu_reference.py'))],env=env,check=True)
with open(ROOT/'revision/logs/ann.log','a') as f:subprocess.run([sys.executable,str(Path(__file__).with_name('ann_efficiency.py'))],env=env,stdout=f,stderr=subprocess.STDOUT)
