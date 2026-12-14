"""Retrospective, fixed-seed protocol audit; never fabricate missing grid cells."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,time,concurrent.futures
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT.parent
sys.path.insert(0,str(ROOT/'DUET'))
import numpy as np, torch
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from duet import ops
OUT=ROOT/'revision/raw/protocol';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
def coassoc(L,k,seed=1000):
 n=L.shape[1]; width=max(k,int(L.max())+1); H=np.zeros((n,len(L)*width))
 for b,l in enumerate(L): H[np.arange(n),b*width+l]=1
 _,v=eigh(H.T@H,subset_by_index=(H.shape[1]-k,H.shape[1]-1))
 E=H@v[:,::-1];E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-12
 return KMeans(k,n_init=10,random_state=seed).fit_predict(E)
def met(y,p):return (100*np.array(ops.metrics(y,p))).tolist()
def run(task):
 method,name=task;target=OUT/f'{method}__{name}.json'
 if target.exists():return
 t=time.time();p=BASE/'cache/baselines'/method;yp=BASE/'data/npz'/f'{name}.npz'
 with np.load(yp) as z:y=z['y'];k=int(y.max()+1)
 out=dict(method=method,dataset=name,k=k,n=len(y),majority_rate=float(np.bincount(y).max()/len(y)),seeds=list(range(10)),grid_single=[],grid_consensus=[],status='complete')
 labels={};of=p/f'{name}_O.npz'; lf=p/f'{name}.npz'
 if of.exists():
  with np.load(of,allow_pickle=False) as z:
   L=z['L'];cfg=json.loads(str(z['configs']));d=int(z['default_config'])
   out['oracle_seed']=z['seeds'].tolist();out['oracle_default_index']=d
   for c in range(L.shape[1]):
    if (L[0,c]>=0).all():out['grid_single'].append(dict(index=c,config=cfg[c],metrics=met(y,L[0,c])))
 if lf.exists():
  with np.load(lf,allow_pickle=False) as z:
   L=z['L'];cfg=json.loads(str(z['configs']));s=list(z['seeds']);d=int(z['default_config']);U=z['U'] if 'U' in z else None
   ids=[s.index(v) for v in range(10) if v in s]
   out['default_index']=d;out['available_seed_count']=len(s);out['embedding_available']=U is not None
   if len(ids)==10:
    for c in range(L.shape[1]):
     if not (L[ids,c]>=0).all(): continue
     if U is not None and np.isfinite(U[ids,c]).all():
      E=torch.cat([ops.rownorm(torch.tensor(U[i,c].astype(np.float32))) for i in ids],1)
      lab=ops.kmeans(E,k,n_init=10,gen=torch.Generator().manual_seed(4242)).numpy();readout='embedding concatenation'
     else:lab=coassoc(L[ids,c],k);readout='coassociation H V (retains singular values)'
     cell=dict(index=c,config=cfg[c],metrics=met(y,lab),single_seed0=met(y,L[ids[0],c]),single_mean=np.mean([met(y,L[i,c]) for i in ids],0).tolist(),readout=readout)
     out['grid_consensus'].append(cell);labels[f'consensus_{c}']=lab.astype('int16')
     if c==d:
      out['default_cluster_sizes']=np.bincount(lab,minlength=k).tolist();out['default_seed_cluster_counts']=[int(len(np.unique(L[i,c]))) for i in ids]
     if name=='ACM': labels[f'singles_{c}']=L[ids,c].astype('int16')
 if out['grid_single']:
  best=max(out['grid_single'],key=lambda c:c['metrics'][0]);out['oracle_single']=best
  matching=[c for c in out['grid_consensus'] if c['config']==best['config']]
  out['single_winner_ten_seed']=matching[0] if matching else None
 if out['grid_consensus']:out['oracle_consensus_available_grid']=max(out['grid_consensus'],key=lambda c:c['metrics'][0])
 out['same_grid_covered']=bool(out['grid_single']) and {json.dumps(c['config'],sort_keys=True) for c in out['grid_single']}=={json.dumps(c['config'],sort_keys=True) for c in out['grid_consensus']}
 out['elapsed']=time.time()-t
 target.write_text(json.dumps(out,indent=1,allow_nan=False));np.savez_compressed(target.with_suffix('.npz'),y=y,**labels)
 return f'{method} {name}: {len(out["grid_single"])} single / {len(out["grid_consensus"])} consensus'
if __name__=='__main__':
 names=sorted(p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json'))
 methods=sorted(p.name for p in (BASE/'cache/baselines').iterdir() if p.is_dir() and not p.name.startswith('_'))
 tasks=[(m,n) for m in methods for n in names if (BASE/'cache/baselines'/m/f'{n}.npz').exists() or (BASE/'cache/baselines'/m/f'{n}_O.npz').exists()]
 with concurrent.futures.ProcessPoolExecutor(4) as pool:
  for r in pool.map(run,tasks):
   if r:print(r,flush=True)
