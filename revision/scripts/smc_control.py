"""SMC official DBLP-demo equations, extended to all supplied graph views.
The released lmv.m uses box constraints (not a simplex) and degree-sampled anchors.
Keep that released implementation even though the paper discusses k-means anchors.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np,torch,scipy.sparse as sp
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from duet import ops,load
OUT=ROOT/'revision/raw/smc';OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
def boxqp(H,F,maxiter=10000,tol=1e-7):
 L=torch.linalg.eigvalsh(H)[-1];Z=torch.zeros_like(F);Y=Z.clone();a=1.;res=float('inf')
 for it in range(maxiter):
  N=(Y-(H@Y+F)/L).clamp(0,1);b=(1+(1+4*a*a)**.5)/2;Y=N+(a-1)/b*(N-Z);Z=N;a=b
  if it%50==0:
   res=float((Z-(Z-(H@Z+F)/L).clamp(0,1)).abs().max())
   if res<tol:break
 return Z,dict(iterations=it+1,projected_step_residual=res,converged=res<tol)
def verify():
 rng=np.random.default_rng(2026);A=rng.normal(size=(9,4));X=rng.normal(size=(4,11));H=2*A@A.T+40*np.eye(9);F=-2*A@X
 Z,info=boxqp(ops.T(H,dtype=torch.float64),ops.T(F,dtype=torch.float64),tol=1e-10);z=Z.cpu().numpy();errors=[]
 for i in range(F.shape[1]):
  f=F[:,i];r=minimize(lambda q:.5*q@H@q+f@q,np.zeros(9),jac=lambda q:H@q+f,bounds=[(0,1)]*9,method='L-BFGS-B',options={'ftol':1e-15,'gtol':1e-10,'maxiter':10000})
  errors.append(float(abs(z[:,i]-r.x).max()))
 assert max(errors)<1e-6,errors
 (OUT/'solver_validation.json').write_text(json.dumps(dict(max_abs_difference_to_scipy=max(errors),**info)))
def run(name):
 p=OUT/(name+'.json')
 if p.exists():return
 t=time.time();views,y=load(name);n=len(y);k=int(y.max()+1);graphs=[sp.csr_matrix((A+A.T)*.5) for A in views if A.shape==(n,n) and (A>=0).all()];features=[X for X in views if not(X.shape==(n,n) and (X>=0).all())];X=np.concatenate(features,1)
 xs=[];degree=np.zeros(n)
 for A in graphs:
  d=np.asarray(A.sum(1)).ravel();degree+=d;v=np.zeros(n);v[d>0]=d[d>0]**-.5;G=sp.diags(v)@A@sp.diags(v);xs.append(ops.T(.2*X+.8*(G@X)))
 prob=degree**2;prob/=prob.sum();cum=np.cumsum(prob);m=min(95,n-1,int((prob>0).sum()));ls=[];us=[];fit=[];solver=[]
 for seed in range(10):
  start=time.time();rng=np.random.RandomState(seed);idx=[]
  while len(idx)<m:
   q=min(int(np.searchsorted(cum,rng.rand(),side='left')),n-1)
   if q not in idx:idx.append(q)
  zs=[]
  for x in xs:
   h=x[idx];H=2*h@h.T+40*torch.eye(m,device=ops.DEV);F=-2*h@x.T;z,info=boxqp(H,F);zs.append(z);solver.append(info)
  E=ops.spectral_embed(torch.cat(zs,0),k).float();lab=ops.kmeans(E,k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(seed)).cpu().numpy();ls.append(lab);us.append(ops.rownorm(E));torch.cuda.synchronize();fit.append(time.time()-start)
 pred=ops.kmeans(torch.cat(us,1),k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(4242)).cpu().numpy();met=lambda l:(100*np.array(ops.metrics(y,l))).tolist()
 np.savez_compressed(p.with_suffix('.npz'),y=y,L=np.array(ls,dtype='int16'),consensus=pred.astype('int16'))
 p.write_text(json.dumps(dict(dataset=name,method='SMC (released DBLP-demo transfer)',config=dict(filter=.8,m=m,sampling_exponent=2,alpha=20),seeds=list(range(10)),single_metrics=[met(l) for l in ls],consensus=met(pred),seconds=time.time()-t,fit_seconds=fit,solver=solver,adaptations=['generalized graph count','concatenated attributes','zero-degree inverse defined as zero','box QP GPU FISTA verified against scipy','explicit seed and common consensus']),indent=1));print(name,met(pred),flush=True)
if __name__=='__main__':
 verify()
 for name in ['ACM','Cora','CiteSeer','DBLP','Twitter-football','Twitter-olympics','Twitter-politicsie','Twitter-politicsuk']:run(name)
