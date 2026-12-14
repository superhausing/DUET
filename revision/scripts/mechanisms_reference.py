"""Controlled revision experiments. Labels enter evaluate() and diagnostics only.
Shared fitted graphs/embeddings make weighting comparisons exactly paired.
Run from any cwd; paths are relative to this file or DUET_DATA.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='2'
from pathlib import Path
import sys, json, time, argparse, hashlib
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'DUET'))
os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np, torch
from sklearn.metrics import silhouette_score
from duet import DUET, load
from duet import ops
from duet.graph import local_prior

torch.set_num_threads(2)
SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT=Path(os.environ.get('DUET_REVISION_MECHANISM_OUT',ROOT/'revision/raw/mechanisms')); OUT.mkdir(parents=True,exist_ok=True)
def sync():
 if torch.cuda.is_available(): torch.cuda.synchronize()
def km(U,k,seed=777,restarts=10):
 return ops.kmeans(U,k,n_init=restarts,gen=torch.Generator(device=ops.DEV).manual_seed(seed)).cpu().numpy()
def evaluate(E,y):
 E=ops.rownorm(E); labs=[km(E,int(y.max()+1),777+r) for r in range(5)]
 met=np.array([ops.metrics(y,p) for p in labs])*100
 return dict(mean=met.mean(0).tolist(),std=met.std(0).tolist()), np.array(labs,dtype=np.int16)
def soft(a,t=.1):
 a=np.asarray(a); p=np.exp((a-a.max(-1,keepdims=True))/t);return p/p.sum(-1,keepdims=True)
def write(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1,allow_nan=False));tmp.replace(path)
def initial(PV,k,m,seed,ridge=0):
 gen=torch.Generator(device=ops.DEV);As=[]
 for X in PV: As.append(ops.kmeans(X,m,n_init=10,max_iter=100,gen=gen.manual_seed(seed),return_centers=True)[1])
 XX=torch.cat(PV,1); Ac=ops.kmeans(XX,m,n_init=10,max_iter=100,gen=gen,return_centers=True)[1]
 H=torch.stack([2*A@A.T for A in As+[Ac]]);F=torch.stack([-2*A@X.T for X,A in zip(PV+[XX],As+[Ac])])
 if ridge:
  scale=H.diagonal(dim1=-2,dim2=-1).mean(-1)
  H+=ridge*scale[:,None,None]*torch.eye(m,device=ops.DEV)[None]
 Z,_=ops.qp_simplex(H,F); Zref=Z[-1]
 ZA=[];AA=[]
 for i in range(len(PV)):
  p=torch.as_tensor(ops.align_hungarian(Zref,Z[i]),device=ops.DEV); ZA.append(Z[i][p]);AA.append(As[i][p])
 return list(Z[:-1]),As,ZA,AA

def run(name,seeds=10,seed_offset=0,modes=('base','other_view','dedup','ridge')):
 fn=OUT/f'{name}_s{seeds}_o{seed_offset}.json'
 if fn.exists(): return
 t0=time.time();views,y=load(name);k=int(y.max()+1);n=len(y);V=len(views);model=DUET(seeds=seeds)
 PV,gid=model.pseudo_views(views);sync();prep_time=time.time()-t0
 # Duplicates identified by exact equality, never by class labels or accuracy.
 unique=[];mapping=[]
 for p,X in enumerate(PV):
  match=next((j for j,q in enumerate(unique) if X.shape==PV[q].shape and torch.equal(X,PV[q])),None)
  if match is None: match=len(unique);unique.append(p)
  mapping.append(match)
 groups=[list(np.flatnonzero(gid==g)) for g in range(4)]
 dedup_groups=[];dedup_geo=[]
 for g,idx in enumerate(groups):
  ids=sorted(set(mapping[q] for q in idx))
  if ids not in dedup_groups: dedup_groups.append(ids);dedup_geo.append(g)
 Uall={};Lall={};Ag={};times={};cert=[];lite=[];liteparts=[]
 for mode in modes:
  st=time.time();UU=[];LL=[];AG=[]
  Q=[PV[q] for q in unique] if mode=='dedup' else PV
  gr=dedup_groups if mode=='dedup' else groups
  for b in (1,2,5):
   for s in range(seed_offset,seed_offset+seeds):
    Z,A,ZA,AA=initial(Q,k,min(b*k,n//2),s,1e-4 if mode=='ridge' else 0)
    selfs=[ops.centroids(X,z,fallback=a) for X,z,a in zip(Q,ZA,AA)]
    cross=[]
    for p,X in enumerate(Q):
     idx=[q for q in range(len(Q)) if q!=p and (mode!='other_view' or q%V!=p%V)]
     if not idx: raise ValueError('cross estimator has no source')
     cross.append(ops.centroids(X,sum(ZA[q] for q in idx)/len(idx),fallback=AA[p]))
    us=[];ls=[];ag=[]
    for gi,idx in enumerate(gr):
     usg=[];lsg=[]
     for D in (selfs,cross):
      U=ops.rownorm(ops.spectral_embed(model.teacher_graph([Q[q] for q in idx],[D[q] for q in idx]),k).float())
      usg.append(U);lsg.append(km(U,k,s,5))
     us.append(torch.cat(usg,1)/np.sqrt(2));ls.append(lsg);ag.append(ops.nmi(*lsg))
     cert.append(dict(mode=mode,budget=b,seed=s,geometry=gi,R=sum(ops.acc(y,l) for l in lsg)/2,A=ops.acc(*lsg),NMI=ag[-1]))
    UU.append(us);LL.append(ls);AG.append(ag)
    if mode=='base':
     # No alignment, teacher centroids, prior or agreement in DUET-lite.
     pieces=[ops.rownorm(ops.spectral_embed(z,k).float()) for z in Z]
     lite.append(torch.cat(pieces,1));liteparts.extend([km(u,k,s,5) for u in pieces])
    print(name,mode,b,s,'elapsed',round(time.time()-t0),flush=True)
  Uall[mode]=UU;Lall[mode]=np.array(LL);Ag[mode]=np.array(AG);sync();times[mode]=time.time()-st
 result={};pred={};weights={}
 def fuse(mode,pi,tag):
  E=torch.cat([torch.cat([float(np.sqrt(pi[r,g]))*U for g,U in enumerate(us)],1) for r,us in enumerate(Uall[mode])],1)
  result[tag],pred[tag]=evaluate(E,y);weights[tag]=pi.tolist()
  if mode=='base' and tag=='base' and seed_offset==0 and name in ['100Leaves','Caltech101-20','ProteinFold']:
   embdir=ROOT/'revision/raw/compression_inputs';embdir.mkdir(exist_ok=True)
   torch.save(dict(E=ops.rownorm(E).cpu(),y=y,reference_metrics=result[tag]),embdir/(name+'.pt'))
 for mode in modes:
  fuse(mode,soft(Ag[mode]),mode)
 if 'base' in modes:
  a=Ag['base'];R,G=a.shape
  fuse('base',np.ones_like(a)/G,'uniform');fuse('base',np.eye(G)[a.argmax(1)],'hard')
  # Stability compares the same teacher across independent anchor seeds within a budget.
  st=np.zeros((R,G)); ls=Lall['base']
  for r in range(R):
   peers=[q for q in range(R) if q//seeds==r//seeds and q!=r]
   for g in range(G): st[r,g]=np.mean([ops.nmi(ls[r,g,t],ls[q,g,t]) for q in peers for t in range(2)]) if peers else 0
  fuse('base',soft(st),'seed_stability')
  center=np.zeros_like(a);sil=np.zeros_like(a)
  sub=np.sort(np.random.default_rng(20261129).choice(n,min(512,n),replace=False))
  common=ops.rownorm(torch.cat(PV[:V],1))[sub].cpu().numpy()
  for r,us in enumerate(Uall['base']):
   fused=km(torch.cat(us,1),k,777,10)
   for g in range(G):
    center[r,g]=np.mean([ops.nmi(ls[r,g,t],fused) for t in range(2)])
    scores=[]
    for t in range(2):
     labels=ls[r,g,t,sub]
     scores.append(silhouette_score(common,labels) if 1<len(np.unique(labels))<len(sub) else -1.)
    sil[r,g]=np.mean(scores)
  fuse('base',soft(center),'fused_centrality');fuse('base',soft(sil),'silhouette')
  for tau in (.03,.3,1.): fuse('base',soft(a,tau),f'tau_{tau}')
  result['lite'],pred['lite']=evaluate(torch.cat(lite,1),y)
  # K-means consensus on the same pool of 240 teacher partitions (KCC-style one-hot embedding).
  parts=ls.reshape(-1,n); onehots=[torch.nn.functional.one_hot(torch.as_tensor(p.astype('int64'),device=ops.DEV),k).float() for p in parts]
  result['partition_consensus'],pred['partition_consensus']=evaluate(torch.cat(onehots,1),y)
 sync()
 info=dict(dataset=name,n=n,k=k,seeds=seeds,seed_offset=seed_offset,budgets=[1,2,5],readouts=list(range(777,782)),modes=list(modes),metrics=result,weights=weights,cert=cert,exact_duplicate_map=mapping,unique_pseudoviews=len(unique),total_pseudoviews=len(PV),unique_geometries=len(dedup_groups),preprocess_seconds=prep_time,fit_seconds=times,total_seconds=time.time()-t0,device=str(ops.DEV),source_sha256=SOURCE_SHA256)
 np.savez_compressed(fn.with_suffix('.npz'),y=y,**{f'pred_{key}':val for key,val in pred.items()},**{f'teachers_{key}':val.astype(np.int16) for key,val in Lall.items()})
 write(fn,info);print('DONE',name,round(time.time()-t0),{key:round(val['mean'][0],2) for key,val in result.items()},flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--data',nargs='+',required=True);ap.add_argument('--seeds',type=int,default=10);ap.add_argument('--offset',type=int,default=0);ap.add_argument('--modes',nargs='+',default=['base','other_view','dedup','ridge']);a=ap.parse_args()
 for name in a.data: run(name,a.seeds,a.offset,a.modes)
