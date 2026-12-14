import os
for _thread_key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[_thread_key]='2'
"""Fixed synthetic stress test: correlated nuisance independent of target labels.
No variant/seed is chosen using outcomes. All 5 generations and 3 strengths retained.
"""
from pathlib import Path
import numpy as np,os,sys,json,subprocess
ROOT=Path(__file__).resolve().parents[2];dest=ROOT/'revision/synthetic_data';dest.mkdir(exist_ok=True);out=ROOT/'revision/raw/shared_nuisance';out.mkdir(parents=True,exist_ok=True)
names=[]
for seed in range(5):
 rng=np.random.default_rng(99100+seed);n=600;k=4;target=np.tile(np.arange(k),n//k);rng.shuffle(target);nuisance=np.tile(np.arange(k),n//k);rng.shuffle(nuisance)
 centers=[rng.normal(size=(k,8)) for v in range(3)];bad=rng.normal(size=(k,8));eps=[rng.normal(size=(n,16))*.35 for v in range(3)]
 for strength in [0,1,4]:
  name=f'nuisance_s{seed}_a{strength}';names.append(name);views=[np.concatenate([centers[v][target],strength*bad[nuisance]],1)+eps[v] for v in range(3)]
  np.savez_compressed(dest/(name+'.npz'),V=3,y=target,nuisance=nuisance,**{f'X{v}':x for v,x in enumerate(views)})
(out/'protocol.json').write_text(json.dumps(dict(generation_seeds=list(range(99100,99105)),n=600,k=4,views=3,dimensions=16,target_dimensions=8,shared_nuisance_dimensions=8,strengths=[0,1,4],noise_sd=.35,modes=['base','other_view','dedup'],note='independent balanced nuisance groups; feature-scale strength is partly removed by standardized geometries, by design')))
env=dict(os.environ,DUET_DATA=str(dest),DUET_REVISION_MECHANISM_OUT=str(out))
for name in names:
 with open(ROOT/'revision/logs'/f'{name}.log','w') as f:subprocess.run([sys.executable,str(Path(__file__).with_name('mechanisms.py')),'--data',name,'--modes','base','other_view','dedup'],env=env,stdout=f,stderr=subprocess.STDOUT)
