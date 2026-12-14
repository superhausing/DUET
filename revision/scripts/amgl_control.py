"""AMGL Algorithm 2, IJCAI 2016: reference implementation from the paper.
Raw feature 5-NN adaptive graph, normalized Laplacian fixed without labels.
The paper selected the better normalized/unnormalized result; we do not.
Eigenvectors 2..k+1 and inverse-square-root trace weights follow Algorithm 2.
"""
import os
for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[x]='1'
from pathlib import Path
import sys,json,time,signal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np,torch,scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from duet import load,ops
OUT=ROOT/'revision/raw/amgl';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
def alarm(*args):raise TimeoutError('900-second per-fit budget')
def graph(X):
 X=ops.T(X);n=len(X);s=min(5,n-2);ids=[];vals=[]
 for start in range(0,n,512):
  D=torch.cdist(X[start:start+512],X)**2
  ar=torch.arange(len(D),device=ops.DEV);D[ar,ar+start]=float('inf')
  v,idx=torch.topk(D,s+1,largest=False,dim=1);num=(v[:,s:s+1]-v[:,:s]).clamp_min(0);den=num.sum(1,keepdim=True)
  W=torch.where(den>1e-12,num/den.clamp_min(1e-12),torch.full_like(num,1/s));ids.append(idx[:,:s].cpu().numpy());vals.append(W.cpu().numpy())
 col=np.concatenate(ids);val=np.concatenate(vals);W=sp.csr_matrix((val.ravel(),(np.repeat(np.arange(n),s),col.ravel())),shape=(n,n));W=(W+W.T)*.5
 d=np.asarray(W.sum(1)).ravel();inv=1/np.sqrt(np.maximum(d,1e-12));L=sp.eye(n)-sp.diags(inv)@W@sp.diags(inv);return L.tocsr()
def run(name):
 p=OUT/(name+'.json')
 if p.exists():return
 t=time.time();Xs,y=load(name);k=int(y.max()+1);signal.signal(signal.SIGALRM,alarm);signal.alarm(900)
 try:
  Ls=[graph(X) for X in Xs];weights=np.ones(len(Ls))/len(Ls);history=[];old=None
  for it in range(50):
   L=sum(w*l for w,l in zip(weights,Ls));ev,F=eigsh(L,k=k+1,sigma=-1e-6,which='LM',v0=np.random.default_rng(0).normal(size=len(y)),tol=1e-7,maxiter=10000);order=np.argsort(ev);F=F[:,order[1:k+1]]
   tr=np.array([np.sum(F*(l@F)) for l in Ls]);obj=np.sqrt(np.maximum(tr,0)).sum();history.append(float(obj));weights=.5/np.sqrt(np.maximum(tr,1e-12))
   if old is not None and abs(old-obj)<=1e-6*max(1,abs(old)):break
   old=obj
  labs=[KMeans(k,n_init=10,random_state=s).fit_predict(F) for s in range(10)]
  # Embedding is deterministic, so concatenating identical copies is equivalent.
  pred=KMeans(k,n_init=10,random_state=4242).fit_predict(F);M=np.array([ops.metrics(y,l) for l in labs])*100
  res=dict(dataset=name,method='AMGL (paper reference implementation)',mean=M.mean(0).tolist(),std=M.std(0).tolist(),consensus=(100*np.array(ops.metrics(y,pred))).tolist(),weights=weights.tolist(),objective=history,iterations=len(history),seconds=time.time()-t,seeds=list(range(10)),knn=5,laplacian='normalized; fixed without labels',status='complete')
  np.savez_compressed(p.with_suffix('.npz'),y=y,L=np.array(labs,dtype='int16'),consensus=pred.astype('int16'))
 except Exception as e:res=dict(dataset=name,status='failed',error=repr(e),seconds=time.time()-t)
 finally:signal.alarm(0)
 p.write_text(json.dumps(res,indent=1));print(name,res['status'],res.get('consensus'),flush=True)
if __name__=='__main__':
 names=['MSRCv1','Handwritten','CiteSeer','NUS-WIDE']
 names += [p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json')) if p.stem not in names]
 for name in names:run(name)
