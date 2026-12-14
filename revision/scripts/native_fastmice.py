"""Raw-input FastMICE with the same OpenBLAS backend and consensus as the four-geometry control."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(Path(__file__).parent));os.environ.setdefault('DUET_DATA',str(ROOT/'data/npz'))
import numpy as np,scipy.io as sio
from duet import load,ops
from pipeline_controls import coassoc
OUT=ROOT/'revision/raw/fastmice_native_openblas';OUT.mkdir(exist_ok=True)
def _run(name):
 d=OUT/name;d.mkdir(exist_ok=True)
 if (d/'summary.json').exists():return
 X,y=load(name);k=int(y.max()+1);V=len(X);cell=np.empty((1,V),dtype=object)
 for v,x in enumerate(X):cell[0,v]=x.astype('float64')
 inp=d/'input.mat';sio.savemat(inp,dict(X=cell));labs=[];times=[]
 for seed in range(10):
  p=d/f's{seed}.npz'
  if p.exists():
   z=np.load(p);labs.append(z['L']);times.append(float(z['seconds']));continue
  dest=d/'output.mat';official=ROOT/'revision/external/FastMICE';patch=ROOT/'DUET/baselines/octave/fastmice';code=f"pkg load statistics;warning('off','all');addpath('{official}');addpath('{patch}');load('{inp}');L=runFastMICE_x(X,{k},20,1000,5,'euclidean',{seed});save('-v7','{dest}','L');"
  start=time.time()
  try:
   with open(d/f's{seed}.log','w') as f:r=subprocess.run(['octave','--quiet','--eval',code],stdout=f,stderr=subprocess.STDOUT,timeout=895,check=True)
   lab=np.unique(sio.loadmat(dest)['L'].ravel(),return_inverse=True)[1];sec=time.time()-start;np.savez_compressed(p,L=lab.astype('int16'),seconds=sec);labs.append(lab);times.append(sec)
  except Exception as e:
   (d/f's{seed}.error.json').write_text(json.dumps(dict(error=repr(e),seconds=time.time()-start)));return
  print(name,seed,sec,flush=True)
 pred=coassoc(labs,k);np.savez_compressed(d/'predictions.npz',L=np.array(labs,dtype='int16'),consensus=pred.astype('int16'),y=y)
 (d/'summary.json').write_text(json.dumps(dict(dataset=name,method='FastMICE native raw inputs',seeds=list(range(10)),consensus=(100*np.array(ops.metrics(y,pred))).tolist(),fit_seconds=times,backend=os.path.realpath('/usr/lib/x86_64-linux-gnu/libblas.so.3'),threads=2,input='unaltered supplied views; no DUET geometry construction or smoothing',configuration=dict(M=20,p=1000,K=5,distance='euclidean')),indent=1))
 inp.unlink(missing_ok=True);(d/'output.mat').unlink(missing_ok=True)
def run(name):
 import fcntl
 d=OUT/name;d.mkdir(exist_ok=True)
 with open(d/'.run.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);return _run(name)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--data',nargs='+');a=ap.parse_args()
 names=['MSRCv1','BBCSport','Cora']+[p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json')) if p.stem not in ['MSRCv1','BBCSport','Cora']]
 for name in (a.data or names):run(name)
