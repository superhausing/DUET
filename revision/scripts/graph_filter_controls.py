"""MvAGC equation-preserving generalization of the official ACM two-graph script.
Use one concatenated attribute matrix, all supplied square relational views, fixed
ACM demo configuration m=60,a=5,filter_order=2,sampling_exponent=4,gamma=-1.
Generalization to arbitrary graph counts and an explicit seed is documented.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[x]='1'
from pathlib import Path
import sys,json,time,ast,contextlib,io
import numpy as np,scipy.sparse as sp
from scipy.linalg import eigh
from sklearn.cluster import KMeans
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'))
from duet import ops
from duet.data import load
OUT=ROOT/'revision/raw/graph_filter';OUT.mkdir(parents=True,exist_ok=True)
def filter_views(X,graphs):
 xs=[];aa=[]
 for A in graphs:
  A=sp.csr_matrix(A)+sp.eye(len(X));D=np.asarray(A.sum(1)).ravel()**-.5;A=sp.diags(D)@A@sp.diags(D)
  xx=X.copy()
  for _ in range(2):xx=.5*(xx+A@xx)
  xs.append(xx);aa.append(A)
 return xs,aa
def solve(xs,aa,idx,a=5):
 anchors=[X[idx] for X in xs];A=[G[idx].toarray() for G in aa];w=np.ones(len(xs));I=np.eye(len(idx))
 for _ in range(20):
  lhs=sum(v*(C@C.T+a*I) for v,C in zip(w,anchors));rhs=sum(v*(C@X.T+a*G) for v,C,X,G in zip(w,anchors,xs,A))
  S=np.linalg.solve(lhs,rhs)
  w=np.array([(np.linalg.norm(X.T-C.T@S)**2+a*np.linalg.norm(S-G)**2)**-.5 for C,X,G in zip(anchors,xs,A)])
 return S
# Numerical equivalence to official two-view solver on fixed inputs/anchors.
def verify():
 source=(ROOT/'revision/external/MvAGC/MvAGCACM.py').read_text();tree=ast.parse(source)
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='FGC_cora_modified')
 scope={'np':np,'sp':sp,'time':time.time}
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<official FGC>','exec'),scope)
 rng=np.random.default_rng(9);X=rng.normal(size=(40,8));G=[(rng.random((40,40))<.1).astype(float) for _ in range(2)];ids=list(range(12))
 with contextlib.redirect_stdout(io.StringIO()):S,_=scope['FGC_cora_modified'](X,G,None,5,2,ids)
 xs,aa=filter_views(X,G);ours=solve(xs,aa,ids);err=float(abs(S-ours).max());assert err<1e-9,err
 (OUT/'numerical_equivalence.json').write_text(json.dumps(dict(max_abs_S_error=err,tolerance=1e-9,source='official FGC_cora_modified; same fixed anchors; synthetic correctness fixture')))
def run(name):
 f=OUT/(name+'.json')
 if f.exists():return
 t=time.time();views,y=load(name,root=str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')));n=len(y);k=int(y.max()+1)
 graphs=[X for X in views if X.shape==(n,n) and (X>=0).all()];features=[X for X in views if not (X.shape==(n,n) and (X>=0).all())]
 if not graphs or not features:raise ValueError('requires both supplied graphs and attributes')
 X=np.concatenate(features,1);xs,aa=filter_views(X,graphs);degree=sum(G.sum(1) for G in graphs);prob=degree**4;prob/=prob.sum()
 m=min(60,n-1,int((prob>0).sum()));ls=[];Us=[];times=[]
 for s in range(10):
  start=time.time();rng=np.random.RandomState(s);ind=[]
  # Match official inverse-CDF rejection sampling, preserving RNG order.
  cumulative=np.cumsum(prob)
  while len(ind)<m:
   v=min(int(np.searchsorted(cumulative,rng.rand(),side='right')),n-1)
   if v not in ind:ind.append(v)
  S=solve(xs,aa,ind);mass=S.sum(1);D=np.zeros_like(mass);D[mass>0]=mass[mass>0]**-.5;Z=D[:,None]*S
  ev,v=eigh(Z@Z.T,subset_by_index=(m-k,m-1));E=Z.T@v;E=E/np.sqrt(np.maximum(ev,1e-300))[None,:]
  lab=KMeans(k,n_init=10,random_state=s).fit_predict(E);ls.append(lab);Us.append(E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-12));times.append(time.time()-start)
 pred=KMeans(k,n_init=10,random_state=4242).fit_predict(np.concatenate(Us,1));met=lambda l:(100*np.array(ops.metrics(y,l))).tolist()
 np.savez_compressed(f.with_suffix('.npz'),y=y,L=np.array(ls,dtype='int16'),consensus=pred.astype('int16'))
 f.write_text(json.dumps(dict(dataset=name,method='MvAGC (fixed ACM-demo transfer)',config=dict(m=m,a=5,filter=2,sampling_exponent=4,gamma=-1,iterations=20),n_graphs=len(graphs),n_attribute_views=len(features),seeds=list(range(10)),single_metrics=[met(l) for l in ls],consensus=met(pred),time=time.time()-t,fit_seconds=times,device='CPU',adaptations=['arbitrary number of supplied graph views','concatenated nonsquare attributes','explicit seeded readout','solve instead of inverse']),indent=1));print(name,met(pred),flush=True)
if __name__=='__main__':
 verify()
 for name in ['ACM','Cora','CiteSeer','DBLP','Twitter-football','Twitter-olympics','Twitter-politicsie','Twitter-politicsuk']:run(name)
