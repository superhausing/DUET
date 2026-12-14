"""Finish all 46-task sensitivity cells; reuse exact historical cells and shared anchor fits."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[x]='2'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(Path(__file__).parent));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
from mechanisms import evaluate,soft,km
from duet import DUET,ops,load
import numpy as np,torch
torch.set_num_threads(2)
OUT=ROOT/'revision/raw/sensitivity';OUT.mkdir(parents=True,exist_ok=True)
params={'lam_0.1':dict(lam=.1),'lam_10':dict(lam=10),'snn_5':dict(s_nn=5),'snn_20':dict(s_nn=20),'budgets_1':{},'budgets_1-2-5-10':{},'tau_0.03':{},'tau_0.3':{},'tau_1.0':{}}
def run(name):
 missing=[tag for tag in params if not (ROOT/'DUET_results/raw/sensitivity'/tag/(name+'.json')).exists() and not (OUT/tag/(name+'.json')).exists()]
 if not missing:return
 t0=time.time();views,y=load(name);k=int(y.max()+1);n=len(y);model=DUET();PV,gid=model.pseudo_views(views);groups=[list(np.flatnonzero(gid==g)) for g in range(4)];blocks={p:[] for p in missing}
 for b in [1,2,5,10]:
  if b==10 and 'budgets_1-2-5-10' not in missing:continue
  for s in range(10):
   selfA,crossA=model.dual_teachers(PV,k,min(b*k,n//2),s)
   active=[p for p in missing if (b!=10 or p=='budgets_1-2-5-10') and (p!='budgets_1' or b==1)]
   # Default teacher embeddings reused by temperature and budget sweeps.
   for cfg in ['default']+[p for p in active if params[p]]:
    tags=[p for p in active if not params[p]] if cfg=='default' else [cfg]
    if not tags:continue
    md=DUET(**({} if cfg=='default' else params[cfg]));us=[];a=[]
    for idx in groups:
     U=[];L=[]
     for A in [selfA,crossA]:
      u=ops.rownorm(ops.spectral_embed(md.teacher_graph([PV[q] for q in idx],[A[q] for q in idx]),k).float());U.append(u);L.append(km(u,k,s,5))
     us.append(ops.rownorm(torch.cat(U,1)));a.append(ops.nmi(*L))
    for tag in tags:
     tau=float(tag.split('_')[1]) if tag.startswith('tau_') else .1;pi=soft(np.array(a)[None,:],tau)[0]
     blocks[tag].append(torch.cat([float(np.sqrt(p))*u for p,u in zip(pi,us)],1))
   print(name,b,s,missing,flush=True)
 for tag,pieces in blocks.items():
  metrics,pred=evaluate(torch.cat(pieces,1),y);p=OUT/tag;p.mkdir(exist_ok=True)
  (p/(name+'.json')).write_text(json.dumps(dict(dataset=name,variant=tag,**metrics,seeds=10,budgets=([1] if tag=='budgets_1' else [1,2,5,10] if tag=='budgets_1-2-5-10' else [1,2,5]),shared_total_seconds=time.time()-t0),indent=1))
  np.savez_compressed(p/(name+'.npz'),L=pred,y=y)
if __name__=='__main__':
 for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json')):
  run(p.stem)
  if torch.cuda.is_available():torch.cuda.empty_cache()
