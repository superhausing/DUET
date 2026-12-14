"""Same smoothed geometry inputs for competitors; per-seed checkpoints and 900s limit."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,argparse,subprocess,signal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(ROOT/'DUET/baselines/py'));sys.path.insert(0,str(ROOT/'DUET/baselines/cvsp'))
os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np,torch,scipy.io as sio
from duet import ops,DUET,load
import duet.data as data
sys.modules['core']=ops;sys.modules['data']=data
import coem,cvsp_core,deep_mvc
from sklearn.cluster import KMeans
from scipy.linalg import eigh
OUT=Path(os.environ.get('DUET_REVISION_PIPELINE_OUT',ROOT/'revision/raw/pipeline'));OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
def coassoc(L,k):
 L=np.asarray(L);n=L.shape[1];H=np.zeros((n,len(L)*k),dtype='float32')
 for i,p in enumerate(L):H[np.arange(n),i*k+p]=1
 h=torch.tensor(H,device=ops.DEV);ev,v=torch.linalg.eigh(h.T@h);E=ops.rownorm(h@v[:,-k:])
 return ops.kmeans(E,k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(4242)).cpu().numpy()
def metrics(y,p):return (100*np.array(ops.metrics(y,p))).tolist()
def timeout(signum,frame):raise TimeoutError('900 second per-fit budget exceeded')
def _run(name,method,offset=0):
 dest=OUT/method/name;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'summary.json').exists():return
 t0=time.time();views,y=load(name)
 from gpu_memory_guard import wait_for_memory,preprocessing_budget
 wait_for_memory(preprocessing_budget(views),name+' '+method)
 k=int(y.max()+1);model=DUET();PV,gid=model.pseudo_views(views);V=len(views);allL=[];allU=[];geos=[];times=[]
 if method=='fastmice':
  PV=[X.cpu() for X in PV]
  if torch.cuda.is_available():torch.cuda.empty_cache()
 for gi,g in enumerate(model.geometries):
  Xs=PV[gi*V:(gi+1)*V];ls=[];us=[]
  duplicate_geometry=None
  if method in {'scmvc','fastmice'}:
   for previous in range(gi):
    if all(torch.equal(x,z) for x,z in zip(Xs,PV[previous*V:(previous+1)*V])):
     duplicate_geometry=model.geometries[previous];break
  for s in range(offset,offset+10):
   f=dest/f'{g}_s{s}.npz'
   if not f.exists() and duplicate_geometry is not None:
    source=dest/f'{duplicate_geometry}_s{s}.npz'
    if source.exists():
     z=np.load(source)
     np.savez_compressed(f,L=z['L'],elapsed=0.,reused_from=source.name,original_fit_seconds=float(z['elapsed']))
   if f.exists():
    z=np.load(f);lab=z['L'];U=torch.tensor(z['U'],device=ops.DEV) if 'U' in z else None;elapsed=float(z['elapsed'])
   else:
    start=time.time();U=None
    signal.signal(signal.SIGALRM,timeout);signal.alarm(900)
    try:
     if method=='coem':lab=coem.coem([ops.rownorm(X) for X in Xs],k,coem.init_indices(len(y),k,[s],10),True)[0][0].cpu().numpy()
     elif method=='cvsp':
      pre=cvsp_core.SeedPrep(Xs,k,min(2*k,len(y)//2),s,qp_kw=dict(max_iter=3000,tol=1e-6))
      r=cvsp_core.run_family(pre,'cvspR',dict(gammas=[100.],lambdas=[100.],alignPara=1e4));U=ops.rownorm(r['U'][0].float());lab=r['L'][0];del pre,r
     elif method=='scmvc':lab,_=deep_mvc.run_scmvc(Xs,k,s,dict(deep_mvc.DEFAULTS['scmvc']))
     elif method=='fastmice':
      mat=dest/'input.mat';out=dest/'output.mat';cell=np.empty((1,V),dtype=object)
      for v,X in enumerate(Xs):cell[0,v]=X.cpu().numpy().astype('float64')
      sio.savemat(mat,dict(X=cell))
      official=ROOT/'revision/external/FastMICE';official=official if official.exists() else ROOT.parent/'ext/huangdonghere_FastMICE';patched=ROOT/'DUET/baselines/octave/fastmice'
      code=f"pkg load statistics; warning('off','all'); addpath('{official}'); addpath('{patched}'); load('{mat}'); L=runFastMICE_x(X,{k},20,1000,5,'euclidean',{s});save('-v7','{out}','L');"
      p=subprocess.run(['octave','--quiet','--eval',code],capture_output=True,text=True,timeout=895)
      (dest/f'{g}_s{s}.log').write_text(p.stdout+p.stderr)
      if p.returncode:raise RuntimeError(p.stderr[-1000:])
      lab=sio.loadmat(out)['L'].ravel().astype('int64');lab=np.unique(lab,return_inverse=True)[1]
      mat.unlink(missing_ok=True);out.unlink(missing_ok=True)
     else:raise ValueError(method)
     if torch.cuda.is_available():torch.cuda.synchronize()
     elapsed=time.time()-start
     np.savez_compressed(f,L=np.asarray(lab,dtype='int16'),elapsed=elapsed,**({'U':U.cpu().numpy()} if U is not None else {}))
    except Exception as e:
     (dest/f'{g}_s{s}.error.json').write_text(json.dumps(dict(error=repr(e),elapsed=time.time()-start)))
     print(name,method,g,s,'FAILED',repr(e),flush=True);return
    finally:signal.alarm(0)
   ls.append(lab);allL.append(lab);times.append(elapsed)
   if U is not None:us.append(U);allU.append(U)
   print(name,method,g,s,round(elapsed,2),flush=True)
  if us:pred=ops.kmeans(torch.cat(us,1),k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(4242)).cpu().numpy()
  else:pred=coassoc(ls,k)
  geos.append(dict(geometry=g,consensus=metrics(y,pred),single_mean=np.mean([metrics(y,l) for l in ls],0).tolist()))
 if allU:pred=ops.kmeans(torch.cat(allU,1),k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(4242)).cpu().numpy()
 else:pred=coassoc(allL,k)
 np.savez_compressed(dest/'predictions.npz',L=np.array(allL,dtype='int16'),consensus=pred.astype('int16'),y=y)
 (dest/'summary.json').write_text(json.dumps(dict(dataset=name,method=method,seeds=list(range(offset,offset+10)),geometries=geos,uniform_consensus=metrics(y,pred),seconds=time.time()-t0,fit_seconds=times,input='DUET smoothed pseudo-views; coEM additionally unit-normalizes each row as required for its cosine distance',budget_seconds_per_fit=900,execution_note='SCMVC and FastMICE may reuse an identical-seed checkpoint only when all input tensors are exactly equal. The geometry multiplicity in consensus is retained; reused files record their source and zero additional fit time. Recorded times describe executed work, not independent retraining of identical inputs.'),indent=1))
def run(name,method,offset=0):
 import fcntl
 dest=OUT/method/name;dest.mkdir(parents=True,exist_ok=True)
 with open(dest/'.run.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _run(name,method,offset)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--data',nargs='+',required=True);ap.add_argument('--method',required=True);ap.add_argument('--offset',type=int,default=0);a=ap.parse_args()
 if a.offset and 'DUET_REVISION_PIPELINE_OUT' not in os.environ:
  ap.error('Nonzero seed blocks require a separate DUET_REVISION_PIPELINE_OUT directory.')
 for name in a.data:run(name,a.method,a.offset)
