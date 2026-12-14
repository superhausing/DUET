"""Official SimpleMKKM with fixed label-free kernels on the eight COMIC tasks.
This is SimpleMKKM, not the separate hyperparameter-free localized variant.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,subprocess,hashlib,argparse
import numpy as np,scipy.io as sio
from scipy.spatial.distance import pdist,squareform
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';OUT=R/'raw/simplemkkm';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'DUET'));os.environ['DUET_DATA']=str(ROOT/'data/npz');from duet import load,ops
SRC=R/'external/SimpleMKKMcodes';NAMES=['MSRCv1','Dermatology','BBCSport','Yale','3Sources','Handwritten','Caltech101-20','Wikipedia']
registry=dict(method='SimpleMKKM official implementation',source='https://github.com/xinwangliu/SimpleMKKMcodes',commit=(SRC/'SOURCE_COMMIT').read_text().strip(),paper='https://xinwangliu.github.io/document/SimpleMKKM.pdf',datasets=NAMES,kernels='For each unmodified input view: linear Gram and RBF exp(-squared_distance/median_positive_squared_distance); center and normalize using official kcenter/knorm',protocol='One converged deterministic optimization initialized at uniform kernel weights, fixed seed 5489 for eigensolver. Twenty final kmeans readouts with ten restarts each, matching author evaluation counts; labels used only after fitting',limit_seconds=900,scope='Known-k fixed-setting kernel baseline. The linked repository contains SimpleMKKM, not the distinct hyperparameter-free localized algorithm.')
p=OUT/'REGISTERED.json'
if not p.exists():p.write_text(json.dumps(registry,indent=2))
def run(name):
 p=OUT/(name+'.json');d=OUT/name;d.mkdir(exist_ok=True)
 if p.exists():return
 views,y=load(name);k=int(y.max()+1);t=time.time();kernels=[]
 for x in views:
  x=np.asarray(x,dtype='float64');K=x@x.T;dist=squareform(pdist(x,'sqeuclidean'));pos=dist[dist>0];scale=np.median(pos) if pos.size else 1.;kernels.extend([K,np.exp(-dist/scale)])
 KH=np.stack(kernels,axis=2);inp=d/'input.mat';out=d/'output.mat';sio.savemat(inp,dict(KH=KH));del KH,kernels
 options="option.seuildiffsigma=1e-5;option.goldensearch_deltmax=1e-3;option.numericalprecision=1e-16;option.firstbasevariable='first';option.nbitermax=500;option.seuil=0;option.seuilitermax=10;option.miniter=0;option.threshold=1e-4;"
 code=f"pkg load statistics;warning('off','all');addpath(genpath('{SRC}'));load('{inp}');rand('twister',5489);randn('state',5489);KH=kcenter(KH);KH=knorm(KH);{options}[U,Sigma,obj]=simpleMKKM(KH,{k},option);U=bsxfun(@rdivide,U,max(sqrt(sum(U.^2,2)),eps));rand('twister',5489);L=zeros(20,{len(y)});for s=1:20,L(s,:)=litekmeans(U,{k},'MaxIter',100,'Replicates',10)';end;save('-v7','{out}','L','U','Sigma','obj');"
 script=d/'run.m';script.write_text(code+'\n')
 try:
  z=subprocess.run(['octave','--quiet',str(script)],capture_output=True,text=True,timeout=900);(d/'run.log').write_text(z.stdout+z.stderr)
  if z.returncode:raise RuntimeError(z.stderr[-1500:])
  z=sio.loadmat(out);L=z['L'].astype('int16');M=100*np.array([ops.metrics(y,l) for l in L]);np.savez_compressed(p.with_suffix('.npz'),y=y,L=L,kernel_weights=z['Sigma'],objective=z['obj'])
  result=dict(dataset=name,status='complete',method='SimpleMKKM official',metrics=M.mean(0).tolist(),std=M.std(0).tolist(),readouts=20,fit_seed=5489,seconds=time.time()-t,iterations=int(z['obj'].size),kernels=2*len(views))
 except Exception as e:result=dict(dataset=name,status='failed',error=repr(e),seconds=time.time()-t)
 inp.unlink(missing_ok=True);p.write_text(json.dumps(result,indent=2));print(name,result,flush=True)
if __name__=='__main__':
 from queue_dependency import wait_for_process
 ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);a=ap.parse_args();wait_for_process(a.after_pid,'published_calibration_final.py')
 for name in NAMES:run(name)
