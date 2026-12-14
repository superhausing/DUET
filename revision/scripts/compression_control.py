"""Compression of the exact same fitted DUET representation, never an extra tuned model."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,time,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(Path(__file__).parent))
import torch,numpy as np
from duet import ops
from mechanisms import evaluate
OUT=ROOT/'revision/raw/compression';OUT.mkdir(exist_ok=True)
def run(name):
 p=OUT/(name+'.json');source=ROOT/'revision/raw/compression_inputs'/(name+'.pt')
 if not source.exists():return p.exists()
 z=torch.load(source,map_location='cpu',weights_only=False)
 source_digest=hashlib.sha256(z['E'].contiguous().numpy().tobytes()).hexdigest()
 if p.exists():
  existing=json.loads(p.read_text())
  if existing.get('source_tensor_sha256')==source_digest:return True
  history=ROOT/'revision/raw/implementation_history/compression'/name/str(time.time_ns());history.mkdir(parents=True,exist_ok=True)
  for old in [p,p.with_suffix('.npz')]:
   if old.exists():shutil.copy2(old,history/old.name)
 from gpu_memory_guard import wait_for_memory
 wait_for_memory(max(1500,int(3*z['E'].numel()*z['E'].element_size()/2**20)+1024),name+' compression')
 E=z['E'].to(ops.DEV);y=z['y'];k=int(y.max()+1);t=time.time();base,lp=evaluate(E,y);torch.cuda.synchronize();base_sec=time.time()-t
 t=time.time();torch.manual_seed(20261129);U,S,V=torch.svd_lowrank(E,q=min(k+20,min(E.shape)-1),niter=4);C=U[:,:k]*S[None,:k];torch.cuda.synchronize();svd_sec=time.time()-t
 t=time.time();projected,lq=evaluate(C,y);unit,lu=evaluate(U[:,:k],y);torch.cuda.synchronize();readout_sec=time.time()-t
 norm2=float((E*E).sum());energy=float((S[:k]**2).sum())/norm2
 np.savez_compressed(p.with_suffix('.npz'),y=y,baseline=lp,projected=lq,unit=lu)
 p.write_text(json.dumps(dict(dataset=name,n=len(y),k=k,source_tensor_sha256=source_digest,original_dimensions=E.shape[1],compressed_dimensions=k,baseline=base,projected_US=projected,unit_U=unit,retained_Frobenius_energy=energy,embedding_bytes=E.numel()*E.element_size(),compressed_bytes=C.numel()*C.element_size(),baseline_readout_seconds=base_sec,compression_seconds=svd_sec,two_compressed_readouts_seconds=readout_sec,solver=dict(method='randomized SVD',q=int(U.shape[1]),power_iterations=4,seed=20261129),note='same fitted representation; U*S preserves projected geometry; U is an additional spectral alternative; compression does not remove initial construction cost; concurrent GPU work prevents isolated speed claims'),indent=1));print(name,base,projected,unit,flush=True);return True
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--data',nargs='+',default=['100Leaves','Caltech101-20','ProteinFold']);parser.add_argument('--once',action='store_true');args=parser.parse_args()
 pending=args.data
 while pending:
  pending=[name for name in pending if not run(name)]
  if pending and args.once:
   print('Waiting for fitted inputs:',pending,flush=True);break
  if pending:time.sleep(30)
