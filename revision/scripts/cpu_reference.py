"""Full CPU DUET: preprocessing, 30 anchor runs and five final readouts."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,resource
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(Path(__file__).parent));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
from duet import load,DUET,ops
from mechanisms import evaluate
import torch,numpy as np
torch.set_num_threads(2);OUT=ROOT/'revision/raw/cpu_reference';OUT.mkdir(exist_ok=True)
for name in ['BBCSport','MSRCv1','Dermatology']:
 p=OUT/(name+'.json')
 if p.exists():continue
 X,y=load(name);t=time.perf_counter();model=DUET();E=model.embed(X,int(y.max()+1));fit=time.perf_counter()-t;M,L=evaluate(E,y);elapsed=time.perf_counter()-t
 np.savez_compressed(p.with_suffix('.npz'),y=y,L=L)
 p.write_text(json.dumps(dict(dataset=name,device=str(ops.DEV),threads=2,fit_including_preprocessing_seconds=fit,readout_seconds=elapsed-fit,total_seconds=elapsed,readouts=5,seeds_per_budget=10,budgets=[1,2,5],metrics=M,peak_process_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,concurrency='other experiment jobs active; descriptive implementation timings, not isolated speedups'),indent=1));print(name,elapsed,M,flush=True)
