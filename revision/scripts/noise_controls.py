"""Matched 10-seed coEM consensus under noise; full DUET BDGP comparator."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(Path(__file__).parent));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np,torch
from duet import load,DUET,ops
from pipeline_controls import coem,coassoc
from mechanisms import evaluate
OUT=ROOT/'revision/raw/noise_controls';OUT.mkdir(parents=True,exist_ok=True)
def run(name,count,method):
 p=OUT/f'{name}_noise{count}_{method}.json'
 if p.exists():return
 t=time.time();X,y=load(name);rng=np.random.default_rng(31337);X=X+[rng.standard_normal((len(y),100)) for _ in range(count)];k=int(y.max()+1)
 if method=='coem':
  ls=coem.coem(coem.prep(X,'sph_z'),k,coem.init_indices(len(y),k,list(range(10)),10),True)[0].cpu().numpy();pred=coassoc(ls,k);metrics=dict(mean=(100*np.array(ops.metrics(y,pred))).tolist(),single_mean=(100*np.mean([ops.metrics(y,l) for l in ls],0)).tolist(),single_std=(100*np.std([ops.metrics(y,l) for l in ls],0)).tolist())
 else:
  model=DUET();E=model.embed(X,k);metrics,ls=evaluate(E,y);pred=ls[0]
 np.savez_compressed(p.with_suffix('.npz'),L=ls,y=y,consensus=pred)
 p.write_text(json.dumps(dict(dataset=name,noise_views=count,method=method,noise_seed=31337,noise_dims=100,seeds=list(range(10)),metrics=metrics,seconds=time.time()-t),indent=1));print(name,count,method,metrics,flush=True)
if __name__=='__main__':
 for name in ['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia','BDGP']:
  for count in [0,1,2]:
   run(name,count,'coem')
   if name=='BDGP':run(name,count,'DUET')
