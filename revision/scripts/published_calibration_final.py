"""Author-input FMVACC, ALPC and RCAGL checks with protocols fixed before outcomes."""
from published_calibration import *
for name,src in [('FMVACC','wangsiwei2010_NeurIPS22-FMVACC'),('ALPC','new_baselines/ALPC/repo'),('RCAGL','new_baselines/RCAGL/repo')]:
 dest=EXT/name
 if not dest.exists():shutil.copytree(ROOT.parent/'ext'/src,dest,ignore=shutil.ignore_patterns('.git','*.mat','*.pdf'))
p=DATA/'FMVACC_3sources.mat'
if not p.exists():shutil.copy2(ROOT.parent/'ext/wangsiwei2010_NeurIPS22-FMVACC/datasets/3-sources.mat',p)
registry=dict(FMVACC=dict(dataset='author 3-sources, 169 samples',paper_ACC=60.37,paper_std=7.13,source='https://proceedings.neurips.cc/paper_files/paper/2022/file/270339c997293ca2988c62f4308e389f-Paper-Conference.pdf',table=2,protocol='Unmodified aligned algo_qp, full 3 x 3 x 4 author grid; best mean of 50 readouts, each 3 kmeans restarts'),ALPC=dict(dataset='author BBCSport, 544 samples',paper_ACC=95.12,author_demo_ACC=95.67,source='https://arxiv.org/pdf/2412.16519',table=2,protocol='Official demo m=15, alpha=90, beta=0.1, max_iter=100; report both demo maximum of 10 readouts and paper maximum of 50, each 20 kmeans restarts'),RCAGL=dict(dataset='author Dermatology',source='https://github.com/Tracesource/RCAGL',source_commit='1a1fa1c866e901ee13f8906cb74fb7c8567fd3c5',paper_ACC=None,protocol='Unmodified demo grid m in k,2k,3k and lambda in 1,100,1000,1e6; official discrete cluster output; original paper numeric target unavailable, so this is implementation validation only'))
p=OUT/'REGISTERED_final.json'
if not p.exists():p.write_text(json.dumps(registry,indent=2))
def fmvacc():
 rows=[];Y=None
 for mult in [1,2,5]:
  for beta in [.01,1,100]:
   for lam in [0,.0001,1,1e4]:
    tag=f'FMVACC_m{mult}_b{beta}_l{lam}'
    code=f"addpath(genpath('{EXT/'FMVACC/ours_aligned'}'));load('{DATA/'FMVACC_3sources.mat'}');Y=Y(:);k=numel(unique(Y));[U,A,Z,iter,obj]=algo_qp(X,Y,{mult}*k,{beta},{lam});U=bsxfun(@rdivide,U,sqrt(sum(U.^2,2)));rand('twister',5489);L=zeros(50,numel(Y));for s=1:50,L(s,:)=litekmeans(U,k,'MaxIter',100,'Replicates',3)';end;save('-v7','@OUT@','L','Y','Z','obj');"
    z=octave(tag,code);metrics_summary(tag,z,60.37,'mean')
    if z is not None:rows.append((json.loads((OUT/tag/'summary.json').read_text())['ACC'],tag,z))
 if len(rows)==36:
  best=max(rows,key=lambda x:x[0]);(OUT/'FMVACC').mkdir(exist_ok=True);metrics_summary('FMVACC',best[2],60.37,'mean',dict(selected_config=best[1],grid_cells=36))
def alpc():
 code=f"addpath(genpath('{EXT/'ALPC/ALPC'}'));load('{DATA/'ALPC_BBCSport.mat'}');Y=Y(:);k=numel(unique(Y));[A,Z,obj,iter]=ALPC(X,100,k,15,90,.1);U=Z';U=bsxfun(@rdivide,U,sqrt(sum(U.^2,2)));rand('twister',5489);L=zeros(50,numel(Y));for s=1:50,L(s,:)=litekmeans(U,k,'MaxIter',100,'Replicates',20)';end;save('-v7','@OUT@','L','Y','Z','obj');"
 z=octave('ALPC',code);metrics_summary('ALPC',z,95.12,'max',dict(readouts='50 as paper'))
 if z is not None:
  (OUT/'ALPC_demo10').mkdir(exist_ok=True);metrics_summary('ALPC_demo10',dict(Y=z['Y'],L=z['L'][:10]),95.67,'max',dict(readouts='first 10 as official demo; no refitting'))
def rcagl():
 # Octave cannot deserialize MATLAB v7.3 cells. Preserve source and convert values without preprocessing.
 native=DATA/'RCAGL_Dermatology.mat';converted=DATA/'RCAGL_Dermatology_v5.mat'
 if not converted.exists():
  with h5py.File(native) as f:
   X=np.empty((1,f['X'].size),object)
   for i,ref in enumerate(f['X'][()].ravel()):X[0,i]=f[ref][()].T
   Y=f['Y'][()].T
  sio.savemat(converted,dict(X=X,Y=Y))
  (OUT/'RCAGL_format_conversion.json').write_text(json.dumps(dict(source=str(native.relative_to(ROOT)),source_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),output=str(converted.relative_to(ROOT)),output_sha256=hashlib.sha256(converted.read_bytes()).hexdigest(),views=[list(x.shape) for x in X.ravel()],operation='Lossless v7.3 cell conversion to v5; transpose HDF storage axes to preserve MATLAB arrays; no normalization'),indent=2))
 rows=[]
 for mult in [1,2,3]:
  for lam in [1,100,1000,1e6]:
   tag=f'RCAGL_m{mult}_l{lam}'
   code=f"addpath(genpath('{EXT/'RCAGL'}'));load('{converted}');Y=Y(:);k=numel(unique(Y));rand('twister',5489);randn('state',5489);[A,C,D,iter,obj,y1]=rcagl(X,Y,{mult}*k,{lam});L=y1(:)';save('-v7','@OUT@','L','Y','C','obj');"
   z=octave(tag,code);metrics_summary(tag,z,None,'mean')
   if z is not None:rows.append((json.loads((OUT/tag/'summary.json').read_text())['ACC'],tag,z))
 if len(rows)==12:
  best=max(rows,key=lambda x:x[0]);(OUT/'RCAGL').mkdir(exist_ok=True);metrics_summary('RCAGL',best[2],None,'mean',dict(selected_config=best[1],grid_cells=12,scope='official demo, no verified original-paper numeric target'))
if __name__=='__main__':
 import argparse
 from queue_dependency import wait_for_process
 ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);a=ap.parse_args();wait_for_process(a.after_pid,'published_calibration_more.py')
 for fun in [alpc,rcagl,fmvacc]:fun()
 (OUT/'final_queue_finished.json').write_text(json.dumps(dict(completed_at=time.time())))
