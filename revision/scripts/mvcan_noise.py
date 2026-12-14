"""Official MVCAN from-scratch fixed BDGP configuration; no label selection.
Retain official training code. Replace only metric callback to capture predictions;
all labels supplied to training are zeros. Actual labels are used after fitting.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,random,signal,argparse,hashlib,contextlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(ROOT/'revision/external/MVCAN'));sys.path.insert(0,str(Path(__file__).parent));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np,torch
from duet import load,ops
import model as official
from configure import get_default_config
from pipeline_controls import coassoc
OUT=ROOT/'revision/raw/mvcan_noise';OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
def alarm(*args):raise TimeoutError('900-second per-seed budget; no partial fit reported as complete')
def run(name,count):
 dest=OUT/f'{name}_noise{count}';dest.mkdir(exist_ok=True)
 if (dest/'summary.json').exists():return
 X,y=load(name);rng=np.random.default_rng(31337);X=X+[rng.standard_normal((len(y),100)) for _ in range(count)];k=int(y.max()+1);cfg=get_default_config('BDGP');cfg['dataset']=name;ls=[];elapsed=[]
 for seed in range(10):
  p=dest/f's{seed}.npz'
  if p.exists():
   z=np.load(p);ls.append(z['L']);elapsed.append(float(z['seconds']));continue
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);start=time.time();captured=[]
  def record(unused,pred):captured.append(np.array(pred,copy=True));return 0.,0.,0.
  official.test=record
  model=official.MvCAN(cfg,len(X),[x.shape[1] for x in X],n_clusters=k,seed=seed,data_size=len(y));model.to_device(ops.DEV);optim=[torch.optim.Adam(m.parameters(),lr=cfg['training']['lr']) for m in model.autoencoders];xs=[ops.T(x) for x in X]
  signal.signal(signal.SIGALRM,alarm);signal.alarm(900)
  try:
   with open(dest/f's{seed}.log','w') as log,contextlib.redirect_stdout(log):model.train(cfg,xs,[np.zeros(len(y),dtype='int64')],optim,ops.DEV)
   torch.cuda.synchronize();lab=captured[-1];seconds=time.time()-start
   np.savez_compressed(p,L=lab.astype('int16'),seconds=seconds);ls.append(lab);elapsed.append(seconds)
   print(name,count,seed,'complete',seconds,flush=True)
  except Exception as e:
   (dest/f's{seed}.error.json').write_text(json.dumps(dict(error=repr(e),seconds=time.time()-start)));print(name,count,seed,'failed',repr(e),flush=True)
  finally:
   signal.alarm(0);del model,optim,xs;torch.cuda.empty_cache()
 if len(ls)!=10:return
 pred=coassoc(ls,k);M=100*np.array([ops.metrics(y,l) for l in ls]);np.savez_compressed(dest/'predictions.npz',L=np.array(ls,dtype='int16'),y=y,consensus=pred.astype('int16'))
 (dest/'summary.json').write_text(json.dumps(dict(dataset=name,noise_views=count,noise_seed=31337,noise_dimensions=100,method='MVCAN official code; BDGP fixed transfer',config=cfg,seeds=list(range(10)),single_mean=M.mean(0).tolist(),single_std=M.std(0).tolist(),consensus=(100*np.array(ops.metrics(y,pred))).tolist(),fit_seconds=elapsed,official_model_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),label_usage='dummy zeros during fitting; capture last official epoch-1000 prediction; true labels only in final metrics',published_dataset_equivalence='not established; current BDGP features may differ from authors BDGP2V_N.mat'),indent=1))
if __name__=='__main__':
 for n in ['BDGP']:
  for c in [0,1,2]:run(n,c)
