"""CVSP same-input control with DUET's three anchor budgets and ten seeds each.
Reuse the already completed m=2k fits exactly; refit only m=k and m=5k.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
import sys,json,time,signal,fcntl
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(ROOT/'DUET/baselines/cvsp'));sys.path.insert(0,str(Path(__file__).parent));os.environ.setdefault('DUET_DATA',str(ROOT/'data/npz'))
import numpy as np,torch
from duet import DUET,load,ops
import cvsp_core as core
from gpu_memory_guard import wait_for_memory,preprocessing_budget
OUT=ROOT/'revision/raw/cvsp_matched_budgets';OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
def alarm(*a):raise TimeoutError('900-second per-fit budget')
def save_npz(path,**payload):
 temporary=path.with_name(path.name+'.tmp.npz');np.savez_compressed(temporary,**payload);temporary.replace(path)
def _run(name):
 d=OUT/name;d.mkdir(exist_ok=True)
 if (d/'summary.json').exists():return
 views,y=load(name);k=int(y.max()+1);wait_for_memory(preprocessing_budget(views),name+' CVSP three budgets');PV,gid=DUET().pseudo_views(views);blocks=[];labels=[];fits=[];t=time.time()
 for b in [1,2,5]:
  for gi,g in enumerate(DUET().geometries):
   X=[PV[q] for q in np.flatnonzero(gid==gi)]
   duplicate=next((j for j in range(gi) if all(torch.equal(a,z) for a,z in zip(X,[PV[q] for q in np.flatnonzero(gid==j)]))),None)
   for seed in range(10):
    path=ROOT/'revision/raw/pipeline/cvsp'/name/f'{g}_s{seed}.npz' if b==2 else d/f'b{b}_{g}_s{seed}.npz'
    if b!=2 and duplicate is not None and not path.exists():
     source=d/f'b{b}_{DUET().geometries[duplicate]}_s{seed}.npz'
     with np.load(source) as z:
      original=float(z['original_fit_seconds']) if 'original_fit_seconds' in z else float(z['elapsed'])
      save_npz(path,U=z['U'],L=z['L'],elapsed=0.,reused_from=source.name,original_fit_seconds=original)
    if path.exists():
     z=np.load(path);U=ops.T(z['U']);lab=z['L'];sec=float(z['elapsed'])
    else:
     start=time.time();signal.signal(signal.SIGALRM,alarm);signal.alarm(900)
     try:
      pre=core.SeedPrep(X,k,min(b*k,len(y)//2),seed,qp_kw=dict(max_iter=3000,tol=1e-6));r=core.run_family(pre,'cvspR',dict(gammas=[100.],lambdas=[100.],alignPara=1e4));U=ops.rownorm(r['U'][0].float());lab=r['L'][0];torch.cuda.synchronize();sec=time.time()-start;save_npz(path,U=U.cpu().numpy(),L=np.asarray(lab,dtype='int16'),elapsed=sec);del pre,r
     except Exception as e:
      (d/f'b{b}_{g}_s{seed}.error.json').write_text(json.dumps(dict(error=repr(e),elapsed=time.time()-start)));return
     finally:signal.alarm(0)
    blocks.append(U);labels.append(lab);fits.append(sec);print(name,b,g,seed,sec,flush=True)
 pred=ops.kmeans(torch.cat(blocks,1),k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(4242)).cpu().numpy()
 save_npz(d/'predictions.npz',y=y,L=np.asarray(labels,dtype='int16'),consensus=pred.astype('int16'))
 (d/'summary.json').write_text(json.dumps(dict(dataset=name,consensus=(100*np.array(ops.metrics(y,pred))).tolist(),budgets=[1,2,5],seeds=list(range(10)),geometries=list(DUET().geometries),fit_count=len(fits),fit_seconds=fits,elapsed_including_cached_reuse=time.time()-t,config=dict(gamma=100,lam=100,alignPara=1e4),reuse='m=2k: exact existing same-pipeline checkpoints; exact-input identical-seed geometry fits may be reused at other budgets after independent numerical validation; all 120 embeddings retain original multiplicity and are fused uniformly'),indent=1));print('DONE',name,flush=True)
def run(name):
 d=OUT/name;d.mkdir(exist_ok=True)
 with (d/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _run(name)
if __name__=='__main__':
 # Heavy scalability comparisons get GPU priority; this extension then resumes automatically.
 import argparse
 from queue_dependency import wait_for_process
 ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);ap.add_argument('--data',nargs='+');a=ap.parse_args();wait_for_process(a.after_pid,'ann_efficiency.py')
 for name in a.data or [p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json'))]:
  run(name)
  if torch.cuda.is_available():torch.cuda.empty_cache()
