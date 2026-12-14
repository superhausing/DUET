"""Exact versus FAISS HNSW smoothing; same full DUET configuration and readouts.
Search recall uses a fixed 256-query sample and exact distances, never labels.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[x]='2'
from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import torch,numpy as np,faiss
from duet import DUET,load,ops
import duet.model as model_module
faiss.omp_set_num_threads(2);torch.set_num_threads(2)
OUT=ROOT/'revision/raw/ann';OUT.mkdir(parents=True,exist_ok=True)
records=[]
def ann_smooth(Xs,knn=10):
 t=time.time();X=torch.cat(Xs,1).float();data=X.cpu().numpy().copy();n,d=data.shape
 index=faiss.IndexHNSWFlat(d,32);index.hnsw.efConstruction=100;index.hnsw.efSearch=64;index.add(data)
 _,idx=index.search(data,min(knn+1,n));search_time=time.time()-t
 queries=np.sort(np.random.default_rng(20261129).choice(n,min(256,n),replace=False));truth=torch.topk(torch.cdist(X[queries],X),min(knn+1,n),largest=False).indices.cpu().numpy()
 recall=np.mean([len(set(a)&set(b))/len(a) for a,b in zip(idx[queries],truth)])
 records.append(dict(n=n,d=d,seconds=search_time,recall=float(recall),index='HNSWFlat',M=32,efConstruction=100,efSearch=64,threads=2))
 ids=torch.as_tensor(idx,device=ops.DEV);return [.5*(x+x[ids].mean(1)) for x in Xs]
def run(name,backend):
 p=OUT/f'{name}_{backend}.json'
 if p.exists():return
 global records;records=[]
 if backend=='hnsw':model_module.knn_smooth=ann_smooth
 else:from duet.graph import knn_smooth;model_module.knn_smooth=knn_smooth
 from gpu_memory_guard import wait_for_memory
 if torch.cuda.is_available():torch.cuda.empty_cache()
 wait_for_memory(22000,name+' '+backend)
 X,y=load(name);t=time.time();model=DUET();E=model.embed(X,int(y.max()+1));pred=[]
 for s in range(777,782):pred.append(ops.kmeans(E,int(y.max()+1),n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(s)).cpu().numpy())
 torch.cuda.synchronize();elapsed=time.time()-t;M=np.array([ops.metrics(y,p) for p in pred])*100
 np.savez_compressed(p.with_suffix('.npz'),y=y,L=np.array(pred,dtype='int16'))
 p.write_text(json.dumps(dict(dataset=name,backend=backend,mean=M.mean(0).tolist(),std=M.std(0).tolist(),seconds=elapsed,search=records,model_info=model.info,concurrent_jobs='record separately; timings under contention are not isolated hardware speedups'),indent=1));print(name,backend,M.mean(0),elapsed,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--data',nargs='+',default=['QMNIST-120k','CIFAR10']);a=ap.parse_args()
 for name in a.data:
  for backend in ['hnsw','exact']:run(name,backend)
