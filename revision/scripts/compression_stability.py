"""Repeat only the randomized final projection, keeping the fitted DUET model fixed."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,hashlib,argparse
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision'
sys.path.insert(0,str(ROOT/'DUET'))
import numpy as np
import torch
from duet import ops
from mechanisms import evaluate
from queue_dependency import wait_for_process
from gpu_memory_guard import wait_for_memory
OUT=R/'raw/compression_stability';OUT.mkdir(exist_ok=True)
NAMES=['100Leaves','Caltech101-20','ProteinFold']
SEEDS=list(range(20261129,20261134))
torch.set_num_threads(2)

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def run(name):
    dest=OUT/name;dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():return
    source=R/'raw/compression_inputs'/(name+'.pt')
    original=json.loads((R/'raw/compression'/(name+'.json')).read_text())
    z=torch.load(source,map_location='cpu',weights_only=False)
    sha=hashlib.sha256(z['E'].contiguous().numpy().tobytes()).hexdigest()
    assert sha==original['source_tensor_sha256'],(name,'source representation changed')
    wait_for_memory(max(1500,int(z['E'].numel()*z['E'].element_size()*3/2**20)+1024),name+' projection stability')
    E=z['E'].to(ops.DEV);y=z['y'];k=int(y.max()+1);norm2=float((E*E).sum())
    cells=[]
    for seed in SEEDS:
        p=dest/f'seed_{seed}.json';prediction=p.with_suffix('.npz')
        if p.exists():
            cell=json.loads(p.read_text());assert cell['source_tensor_sha256']==sha
            cells.append(cell);continue
        start=time.time()
        if seed==original['solver']['seed']:
            with np.load(R/'raw/compression'/(name+'.npz')) as old:
                lp=old['projected'];lu=old['unit']
            projected=original['projected_US'];unit=original['unit_U']
            energy=original['retained_Frobenius_energy'];reused=True
        else:
            torch.manual_seed(seed)
            U,S,V=torch.svd_lowrank(E,q=min(k+20,min(E.shape)-1),niter=4)
            projected,lp=evaluate(U[:,:k]*S[None,:k],y)
            unit,lu=evaluate(U[:,:k],y)
            energy=float((S[:k]**2).sum())/norm2;reused=False
            torch.cuda.synchronize();del U,S,V
        tmp=prediction.with_name(prediction.name+'.tmp.npz')
        np.savez_compressed(tmp,y=y,projected=lp,unit=lu);tmp.replace(prediction)
        cell=dict(seed=seed,source_tensor_sha256=sha,projected_US=projected,unit_U=unit,
                  retained_Frobenius_energy=energy,reused_original_projection=reused,seconds=time.time()-start)
        write(p,cell);cells.append(cell)
        print(name,seed,projected['mean'],unit['mean'],flush=True)
    write(dest/'summary.json',dict(dataset=name,projection_seeds=SEEDS,source_tensor_sha256=sha,
          baseline=original['baseline'],original_dimensions=E.shape[1],compressed_dimensions=k,
          solver=dict(method='randomized SVD',q=min(k+20,min(E.shape)-1),power_iterations=4),
          readout_seeds=list(range(777,782)),cells=cells,
          scope='Five projection seeds on one unchanged fitted representation; this measures projection variability, not full training variability. All seeds retained, no score-based selection.'))
    del E
    torch.cuda.empty_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);a=ap.parse_args()
    registry=OUT/'REGISTERED.json'
    if not registry.exists():write(registry,dict(registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        datasets=NAMES,projection_seeds=SEEDS,readout_seeds=list(range(777,782)),power_iterations=4,
        q='min(k+20,min(E.shape)-1)',dimensions='k',variants=['US','U'],
        frozen_source='The existing full-model compression inputs, verified by SHA256.',
        motivation='Check whether compact-representation performance is stable across randomized projection seeds.'))
    wait_for_process(a.after_pid,'compression_control.py')
    for name in NAMES:run(name)
