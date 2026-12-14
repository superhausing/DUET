"""Author-bundled input calibration; preserve original evaluation conventions.
Published targets and scope are registered before running. No benchmark result is replaced.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,subprocess,shutil,time,hashlib
import scipy.io as sio,numpy as np,h5py
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';OUT=R/'raw/published_calibration';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'DUET'));from duet import ops
EXT=R/'external';SHIM=OUT/'shims';SHIM.mkdir(exist_ok=True)
(SHIM/'mapstd.m').write_text('function Y=mapstd(X,ym,ys)\nif nargin<2,ym=0;end;if nargin<3,ys=1;end\ns=std(X,0,2);s(s==0)=1;Y=bsxfun(@rdivide,bsxfun(@minus,X,mean(X,2)),s)*ys+ym;\nend\n')
def prepare():
 for name,src in [('SMVSC','Jeaninezpp_SMVSC'),('EMVGC-LG','Tracesource_EMVGC-LG')]:
  source=ROOT.parent/'ext'/src;dest=EXT/name
  if not dest.exists():shutil.copytree(source,dest,ignore=shutil.ignore_patterns('.git','*.mat'))
 data=R/'calibration_data';data.mkdir(exist_ok=True)
 source=ROOT.parent/'ext'
 for name,src in [('FastMICE_OutScene','huangdonghere_FastMICE/data_OutScene.mat'),('SMVSC_Caltech101-20','Jeaninezpp_SMVSC/Caltech101-20.mat'),('FPMVS_author_graph','wangsiwei2010_FPMVS-CAG/res-lmd0/Caltech101-20/_Anch_20_Dim_20.mat')]:
  p=data/(name+'.mat')
  if not p.exists():shutil.copy2(source/src,p)
 p=data/'EMVGC_MFeat.mat'
 if not p.exists():
  with h5py.File(source/'Tracesource_EMVGC-LG/dataset/MFeat.mat') as f:
   X=np.empty((1,f['X'].size),object)
   for i,ref in enumerate(f['X'][()].ravel()):X[0,i]=f[ref][()].T
   Y=f['Y'][()].T;sio.savemat(p,dict(X=X,Y=Y))
 registry=dict(FastMICE=dict(dataset='author OutdoorScene',paper_ACC=69.85,paper_std=3.57,seeds=list(range(20)),source='https://arxiv.org/pdf/2203.11572',table=5,protocol='Unmodified official runFastMICE defaults; average 20 independent fits; Octave/OpenBLAS RNG'),SMVSC=dict(dataset='author Caltech101-20',paper_ACC=61.32,source='https://doi.org/10.1145/3474085.3475516',table=3,protocol='Official algo_qp using Octave quadprog; lambda=1, d=k, m in k,2k,3k; maximum of 50 single kmeans readouts per config, as released evaluation'),FPMVS=dict(dataset='author Caltech101-20',paper_ACC=65.47,author_saved_ACC=66.429,source='https://xinwangliu.github.io/document/TIP1.pdf',table='IV',protocol='Released P-code cannot execute in Octave; compare author-saved graph and lambda=0 equation implementation, each max of 50 readouts'),EMVGC_LG=dict(dataset='author two-view MFeat',paper_ACC=88.53,paper_std=4.87,source='https://arxiv.org/pdf/2309.00024',table=2,protocol='Paper grid (3 anchor counts x 4 lambda x 4 mu); official chained-anchor initialization; vectorized QP port; mean of 50 kmeans readouts per demo code; labels select largest mean; compare selected graph with unmodified official QP core'))
 p=OUT/'REGISTERED.json'
 if not p.exists():p.write_text(json.dumps(registry,indent=2))
 manifest=[]
 for p in data.glob('*.mat'):manifest.append(dict(file=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 (OUT/'input_manifest.json').write_text(json.dumps(manifest,indent=2));return data
DATA=prepare()
def octave(tag,code,seconds=900):
 d=OUT/tag;d.mkdir(exist_ok=True);p=d/'output.mat'
 if p.exists():return sio.loadmat(p)
 prefix=f"pkg load statistics;pkg load optim;warning('off','all');addpath('{SHIM}');"
 code=prefix+code.replace('@OUT@',str(p));script=d/'run.m';script.write_text(code+'\n');t=time.time()
 try:
  z=subprocess.run(['octave','--quiet',str(script)],capture_output=True,text=True,timeout=seconds);(d/'run.log').write_text(z.stdout+z.stderr)
  (d/'timing.json').write_text(json.dumps(dict(seconds=time.time()-t,returncode=z.returncode)))
  if z.returncode:raise RuntimeError(z.stderr[-1200:])
  return sio.loadmat(p)
 except Exception as e:
  (d/'error.json').write_text(json.dumps(dict(error=repr(e),seconds=time.time()-t)));print(tag,'FAILED',repr(e),flush=True);return None
def metrics_summary(tag,z,target,rule,extra=None):
 if z is None:return
 y=np.unique(z['Y'].ravel(),return_inverse=True)[1];L=z['L'].astype('int64');L=L if L.ndim==2 else L[None,:]
 M=np.array([ops.metrics(y,l) for l in L])*100;acc=M[:,0].max() if rule=='max' else M[:,0].mean();row=dict(experiment=tag,reference_ACC=target,ACC=float(acc),difference=float(acc-target) if target is not None else None,single_readout_mean=M.mean(0).tolist(),single_readout_std=M.std(0).tolist(),runs=len(L),selection=rule,**(extra or {}))
 np.savez_compressed(OUT/tag/'predictions.npz',y=y,L=L.astype('int16'),metrics=M)
 (OUT/tag/'summary.json').write_text(json.dumps(row,indent=2));print(tag,row,flush=True)
def fastmice():
 labs=[];Y=None
 for seed in range(20):
  z=octave(f'FastMICE_s{seed}',f"addpath('{EXT/'FastMICE'}');load('{DATA/'FastMICE_OutScene.mat'}');rand('twister',{seed});randn('state',{seed});L=runFastMICE(fea,numel(unique(gt)))';Y=gt;save('-v7','@OUT@','L','Y');")
  if z is not None:labs.append(z['L']);Y=z['Y']
 if len(labs)==20:
  (OUT/'FastMICE').mkdir(exist_ok=True);metrics_summary('FastMICE',dict(L=np.concatenate(labs),Y=Y),69.85,'mean')
def smvsc():
 labs=[]
 for mult in [1,2,3]:
  z=octave(f'SMVSC_m{mult}',f"addpath(genpath('{EXT/'SMVSC'}'));load('{DATA/'SMVSC_Caltech101-20.mat'}');k=numel(unique(Y));[U,V,A,W,Z,iter,obj]=algo_qp(X,Y,1,k,{mult}*k);U=bsxfun(@rdivide,U,sqrt(sum(U.^2,2)));rand('twister',5489);L=zeros(50,numel(Y));for s=1:50,L(s,:)=litekmeans(U,k,'MaxIter',100,'Replicates',1)';end;save('-v7','@OUT@','L','Y','Z','obj');")
  metrics_summary(f'SMVSC_m{mult}',z,61.32,'max')
  if z is not None:labs.append(z['L']);Y=z['Y']
 if len(labs)==3:(OUT/'SMVSC').mkdir(exist_ok=True);metrics_summary('SMVSC',dict(L=np.concatenate(labs),Y=Y),61.32,'max')
def fpmvs():
 common=ROOT/'DUET/baselines/octave/common';port=ROOT/'DUET/baselines/octave/smvsc'
 for mode in ['author_graph','equation_port']:
  fit=f"load('{DATA/'FPMVS_author_graph.mat'}');[U,~,~]=svd(Z','econ');" if mode=='author_graph' else f"out=smvsc_x(X,Y,0,k,k,5489);Z=out.Z;[U,~,~]=svd(Z','econ');"
  z=octave('FPMVS_'+mode,f"addpath('{EXT/'SMVSC'}');addpath('{common}');addpath('{port}');load('{DATA/'SMVSC_Caltech101-20.mat'}');k=numel(unique(Y));{fit}U=bsxfun(@rdivide,U,sqrt(sum(U.^2,2)));rand('twister',5489);L=zeros(50,numel(Y));for s=1:50,L(s,:)=litekmeans(U,k,'MaxIter',100,'Replicates',1)';end;save('-v7','@OUT@','L','Y','Z');")
  metrics_summary('FPMVS_'+mode,z,65.47,'max',dict(scope='saved-author-graph readout' if mode=='author_graph' else 'equation port, not official P-code execution'))
def emvgc():
 d=OUT/'EMVGC_grid';d.mkdir(exist_ok=True)
 # Preserve exact incoming anchors per cell so the selected cell can be checked with official quadprog.
 code=f"addpath(genpath('{EXT/'EMVGC-LG'}'));addpath('{ROOT/'DUET/baselines/octave/common'}');addpath('{ROOT/'DUET/baselines/octave/emvgclg'}');load('{DATA/'EMVGC_MFeat.mat'}');Y=Y(:);k=numel(unique(Y));mult=[1 2 5];ls=[.001 .01 .1 1];mus=[0 1e-4 1 1e4];"
 code+=f"for im=1:3,m=mult(im)*k;A=cell(1,length(X));for v=1:length(X),rand('twister',5489);[~,Av]=litekmeans(X{{v}},m,'MaxIter',100,'Replicates',10);A{{v}}=Av';end;for il=1:4,for iu=1:4,cf=[mult(im),ls(il),mus(iu)];name=sprintf('{d}/m%d_l%d_u%d.mat',im,il,iu);if exist(name,'file'),cached=load(name);A=cached.A;continue;end;A0=A;[U,A,Z,iter,obj]=emvgclg_x(X,Y,m,ls(il),mus(iu),A);U=bsxfun(@rdivide,U,sqrt(sum(U.^2,2)));rand('twister',5489);L=zeros(50,numel(Y));for s=1:50,L(s,:)=litekmeans(U,k,'MaxIter',100,'Replicates',5)';end;save('-v7',name,'L','Y','Z','A','A0','obj','cf');disp(name);fflush(stdout);end;end;end;complete=1;save('-v7','@OUT@','complete');"
 octave('EMVGC_grid',code,7200)
 cells=[]
 for p in sorted(d.glob('m*_l*_u*.mat')):
  z=sio.loadmat(p);Y=np.unique(z['Y'].ravel(),return_inverse=True)[1];M=np.array([ops.metrics(Y,l) for l in z['L']])*100;cells.append((float(M[:,0].mean()),p,z,M))
 if len(cells)!=48:return
 best=max(cells,key=lambda row:row[0]);acc,p,z,M=best;(OUT/'EMVGC_LG').mkdir(exist_ok=True)
 metrics_summary('EMVGC_LG',z,88.53,'mean',dict(selected_config=z['cf'].ravel().tolist(),selected_cell=p.name,grid_cells=48,readout_convention='50 repeats as demo, versus 10 repeats in paper text'))
 mult,lam,mu=z['cf'].ravel();code=f"addpath(genpath('{EXT/'EMVGC-LG'}'));load('{DATA/'EMVGC_MFeat.mat'}');Y=Y(:);load('{p}','A0');[U,A,Z,iter,obj]=my_algo(X,Y,{int(mult*10)},{lam},{mu},A0);save('-v7','@OUT@','Z','obj');"
 ref=octave('EMVGC_official_selected',code,900)
 if ref is not None:
  Z=z['Z'];diff=float(np.max(abs(ref['Z']-Z)));(OUT/'EMVGC_official_selected/validation.json').write_text(json.dumps(dict(max_abs_graph_difference=diff,relative_graph_difference=float(np.linalg.norm(ref['Z']-Z)/np.linalg.norm(ref['Z'])),official_final_objective=float(ref['obj'].ravel()[-1]),port_final_objective=float(z['obj'].ravel()[-1])),indent=2))
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--methods',nargs='+',default=['smvsc','fpmvs','emvgc','fastmice']);a=ap.parse_args()
 for name in a.methods:globals()[name]()
