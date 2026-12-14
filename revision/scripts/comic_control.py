"""COMIC official Python-2 source with print-syntax-only Python-3 conversion.
Use author-demo constants, normalized inputs and native inferred cluster count.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,time,signal,contextlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(ROOT/'revision/external/COMIC/COMIC-release/code'));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import numpy as np
from sklearn.preprocessing import normalize
from duet import load,ops
from comic_py3 import COMIC
OUT=ROOT/'revision/raw/comic';OUT.mkdir(exist_ok=True)
def alarm(*args):raise TimeoutError('900-second run budget')
def run(name):
 p=OUT/(name+'.json')
 if p.exists():return
 X,y=load(name);n=len(y);t=time.time();np.random.seed(0);signal.signal(signal.SIGALRM,alarm);signal.alarm(900)
 try:
  model=COMIC(view_size=len(X),data_size=n,measure='cosine',pair_rate=.9,gamma=1,max_iter=1000,verbose=False)
  with open(OUT/(name+'.log'),'w') as f,contextlib.redirect_stdout(f):lab=model.fit([normalize(x,norm='l2') for x in X])['vote']
  np.savez_compressed(p.with_suffix('.npz'),y=y,L=lab)
  result=dict(dataset=name,method='COMIC official Python3 syntax adaptation',status='complete',metrics=(100*np.array(ops.metrics(y,lab))).tolist(),inferred_clusters=int(len(np.unique(lab))),true_k=int(y.max()+1),seconds=time.time()-t,seed=0,config=dict(knn=10,pair_rate=.9,gamma=1,max_iter=1000),protocol='native inferred-k output; deterministic algorithm with fixed eigensolver seed; no label-based k correction')
 except Exception as e:result=dict(dataset=name,status='failed',error=repr(e),seconds=time.time()-t)
 finally:signal.alarm(0)
 p.write_text(json.dumps(result,indent=1));print(name,result,flush=True)
if __name__=='__main__':
 for name in ['MSRCv1','Dermatology','BBCSport','Yale','3Sources','Handwritten','Caltech101-20','Wikipedia']:run(name)
