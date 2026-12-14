"""Controlled revision experiments. Labels enter evaluate() and diagnostics only.
Shared fitted graphs/embeddings make weighting comparisons exactly paired.
Run from any cwd; paths are relative to this file or DUET_DATA.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='2'
from pathlib import Path
import sys, json, time, argparse, hashlib, shutil
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'DUET'))
os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np, torch
from sklearn.metrics import silhouette_score,pairwise_distances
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
def cpu_snapshot(value):
 if torch.is_tensor(value):return value.detach().cpu()
 if isinstance(value,dict):return {key:cpu_snapshot(item) for key,item in value.items()}
 if isinstance(value,list):return [cpu_snapshot(item) for item in value]
 if isinstance(value,tuple):return tuple(cpu_snapshot(item) for item in value)
 return value
def initial(PV,k,m,seed,ridge=0,anchor_cache=None,source_indices=None,return_cache=False):
 gen=torch.Generator(device=ops.DEV);As=[]
 if anchor_cache is None:
  for X in PV: As.append(ops.kmeans(X,m,n_init=10,max_iter=100,gen=gen.manual_seed(seed),return_centers=True)[1])
  state=gen.get_state()
 else:
  As=[anchor_cache['As'][q] for q in (source_indices if source_indices is not None else range(len(PV)))]
  state=anchor_cache['state'];gen.set_state(state)
 XX=torch.cat(PV,1)
 Ac=anchor_cache['Ac'] if anchor_cache is not None and source_indices is None else ops.kmeans(XX,m,n_init=10,max_iter=100,gen=gen,return_centers=True)[1]
 H=torch.stack([2*A@A.T for A in As+[Ac]]);F=torch.stack([-2*A@X.T for X,A in zip(PV+[XX],As+[Ac])])
 if ridge:
  scale=H.diagonal(dim1=-2,dim2=-1).mean(-1)
  H+=ridge*scale[:,None,None]*torch.eye(m,device=ops.DEV)[None]
 Z,_=ops.qp_simplex(H,F);Zref=Z[-1];ZA=[];AA=[]
 for i in range(len(PV)):
  perm=torch.as_tensor(ops.align_hungarian(Zref,Z[i]),device=ops.DEV);ZA.append(Z[i][perm]);AA.append(As[i][perm])
 result=(list(Z[:-1]),As,ZA,AA)
 return (*result,dict(As=As,Ac=Ac,state=state)) if return_cache else result

def run(name,seeds=10,seed_offset=0,modes=('base','other_view','dedup','ridge')):
 fn=OUT/f'{name}_s{seeds}_o{seed_offset}.json'
 if fn.exists(): return
 t0=time.time();views,y=load(name)
 from gpu_memory_guard import wait_for_memory,preprocessing_budget
 wait_for_memory(preprocessing_budget(views),name+' mechanisms')
 k=int(y.max()+1);n=len(y);V=len(views);model=DUET(seeds=seeds)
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
 Uall={mode:[] for mode in modes};Lall={mode:[] for mode in modes};Ag={mode:[] for mode in modes};times={mode:0. for mode in modes};cert=[];lite=[];liteparts=[]
 checkpoint_dir=OUT/'_fit_checkpoints'/(fn.stem+'_'+'-'.join(modes));checkpoint_dir.mkdir(parents=True,exist_ok=True)
 resumed_checkpoints=0
 for b in (1,2,5):
  for s in range(seed_offset,seed_offset+seeds):
   checkpoint=checkpoint_dir/f'b{b}_s{s}.pt'
   if checkpoint.exists():
    saved=torch.load(checkpoint,map_location=ops.DEV,weights_only=False)
    if saved['source_sha256']!=SOURCE_SHA256:raise RuntimeError('Fit checkpoint source changed: '+str(checkpoint))
    resumed_checkpoints+=1
    for mode in modes:
     Uall[mode].append(saved['U'][mode]);Lall[mode].append(saved['L'][mode]);Ag[mode].append(saved['A'][mode]);times[mode]+=saved['seconds'][mode]
    cert.extend(saved['cert']);lite.extend(saved['lite']);liteparts.extend(saved['liteparts'])
    print(name,'RESTORED',b,s,flush=True);continue
   previous_times=times.copy();cert_start=len(cert);lite_start=len(lite);parts_start=len(liteparts)
   cached_initial=None;anchor_cache=None;cached_self={}
   for mode in modes:
    st=time.time();Q=[PV[q] for q in unique] if mode=='dedup' else PV;gr=dedup_groups if mode=='dedup' else groups
    if mode=='other_view' and cached_initial is not None:
     Z,A,ZA,AA=cached_initial
    else:
     result=initial(Q,k,min(b*k,n//2),s,1e-4 if mode=='ridge' else 0,anchor_cache=anchor_cache,source_indices=unique if mode=='dedup' and anchor_cache is not None else None,return_cache=mode=='base')
     if mode=='base':
      Z,A,ZA,AA,anchor_cache=result;cached_initial=(Z,A,ZA,AA)
     else:Z,A,ZA,AA=result
    selfs=[ops.centroids(X,z,fallback=a) for X,z,a in zip(Q,ZA,AA)]
    cross=[]
    for p,X in enumerate(Q):
     idx=[q for q in range(len(Q)) if q!=p and (mode!='other_view' or q%V!=p%V)]
     if not idx:raise ValueError('cross estimator has no source')
     cross.append(ops.centroids(X,sum(ZA[q] for q in idx)/len(idx),fallback=AA[p]))
    us=[];ls=[];ag=[]
    for gi,idx in enumerate(gr):
     usg=[];lsg=[]
     for teacher,D in enumerate((selfs,cross)):
      if mode=='other_view' and teacher==0 and gi in cached_self:
       U,labels=cached_self[gi]
      else:
       U=ops.rownorm(ops.spectral_embed(model.teacher_graph([Q[q] for q in idx],[D[q] for q in idx]),k).float());labels=km(U,k,s,5)
      if mode=='base' and teacher==0:cached_self[gi]=(U,labels)
      usg.append(U);lsg.append(labels)
     us.append(torch.cat(usg,1)/np.sqrt(2));ls.append(lsg);ag.append(ops.nmi(*lsg))
     cert.append(dict(mode=mode,budget=b,seed=s,geometry=gi,R=sum(ops.acc(y,l) for l in lsg)/2,A=ops.acc(*lsg),NMI=ag[-1]))
    Uall[mode].append(us);Lall[mode].append(ls);Ag[mode].append(ag)
    if mode=='base':
     pieces=[ops.rownorm(ops.spectral_embed(z,k).float()) for z in Z];lite.append(torch.cat(pieces,1));liteparts.extend([km(u,k,s,5) for u in pieces])
    sync();times[mode]+=time.time()-st
    print(name,mode,b,s,'elapsed',round(time.time()-t0),flush=True)
   saved=dict(source_sha256=SOURCE_SHA256,U={m:Uall[m][-1] for m in modes},L={m:Lall[m][-1] for m in modes},A={m:Ag[m][-1] for m in modes},seconds={m:times[m]-previous_times[m] for m in modes},cert=cert[cert_start:],lite=lite[lite_start:],liteparts=liteparts[parts_start:])
   temporary=checkpoint.with_suffix('.pt.tmp');torch.save(cpu_snapshot(saved),temporary);temporary.replace(checkpoint)
 for mode in modes:Lall[mode]=np.array(Lall[mode]);Ag[mode]=np.array(Ag[mode])
 if torch.cuda.is_available():torch.cuda.empty_cache()
 result={};pred={};weights={}
 def fuse(mode,pi,tag):
  E=torch.cat([torch.cat([float(np.sqrt(pi[r,g]))*U for g,U in enumerate(us)],1) for r,us in enumerate(Uall[mode])],1)
  result[tag],pred[tag]=evaluate(E,y);weights[tag]=pi.tolist()
  if mode=='base' and tag=='base' and seed_offset==0 and name in ['100Leaves','Caltech101-20','ProteinFold']:
   embdir=ROOT/'revision/raw/compression_inputs';embdir.mkdir(exist_ok=True)
   temporary=embdir/(name+'.pt.tmp');torch.save(dict(E=ops.rownorm(E).cpu(),y=y,reference_metrics=result[tag]),temporary);temporary.replace(embdir/(name+'.pt'))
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
  distances=pairwise_distances(common,metric='euclidean')
  for r,us in enumerate(Uall['base']):
   fused=km(torch.cat(us,1),k,777,10)
   for g in range(G):
    center[r,g]=np.mean([ops.nmi(ls[r,g,t],fused) for t in range(2)])
    scores=[]
    for t in range(2):
     labels=ls[r,g,t,sub]
     scores.append(silhouette_score(distances,labels,metric='precomputed') if 1<len(np.unique(labels))<len(sub) else -1.)
    sil[r,g]=np.mean(scores)
  fuse('base',soft(center),'fused_centrality');fuse('base',soft(sil),'silhouette')
  for tau in (.03,.3,1.): fuse('base',soft(a,tau),f'tau_{tau}')
  result['lite'],pred['lite']=evaluate(torch.cat(lite,1),y)
  # K-means consensus on the same pool of 240 teacher partitions (KCC-style one-hot embedding).
  parts=ls.reshape(-1,n); onehots=[torch.nn.functional.one_hot(torch.as_tensor(p.astype('int64'),device=ops.DEV),k).float() for p in parts]
  result['partition_consensus'],pred['partition_consensus']=evaluate(torch.cat(onehots,1),y)
 sync()
 info=dict(dataset=name,n=n,k=k,seeds=seeds,seed_offset=seed_offset,budgets=[1,2,5],readouts=list(range(777,782)),modes=list(modes),metrics=result,weights=weights,cert=cert,exact_duplicate_map=mapping,unique_pseudoviews=len(unique),total_pseudoviews=len(PV),unique_geometries=len(dedup_groups),preprocess_seconds=prep_time,fit_seconds=times,total_seconds=time.time()-t0,device=str(ops.DEV),source_sha256=SOURCE_SHA256)
 info.update(resumed_seed_checkpoints=resumed_checkpoints,total_seconds_scope='current invocation; fit_seconds includes restored completed fits when resuming')
 np.savez_compressed(fn.with_suffix('.npz'),y=y,**{f'pred_{key}':val for key,val in pred.items()},**{f'teachers_{key}':val.astype(np.int16) for key,val in Lall.items()})
 write(fn,info);print('DONE',name,round(time.time()-t0),{key:round(val['mean'][0],2) for key,val in result.items()},flush=True)
 shutil.rmtree(checkpoint_dir)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--data',nargs='+',required=True);ap.add_argument('--seeds',type=int,default=10);ap.add_argument('--offset',type=int,default=0);ap.add_argument('--modes',nargs='+',default=['base','other_view','dedup','ridge']);a=ap.parse_args()
 for name in a.data: run(name,a.seeds,a.offset,a.modes)
