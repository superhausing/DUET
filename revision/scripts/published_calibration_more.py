"""Further author-input calibrations: FDAGF, LMVSC and UDBGL.
These diagnostic published protocols remain separate from the label-free benchmark.
"""
from published_calibration import *
for name,src in [('FDAGF','Jeaninezpp_FDAGF'),('LMVSC','sckangz_LMVSC'),('UDBGL','huangdonghere_UDBGL')]:
 dest=EXT/name
 if not dest.exists():shutil.copytree(ROOT.parent/'ext'/src,dest,ignore=shutil.ignore_patterns('.git','*.mat'))
inputs=[('FDAGF_YaleA','Jeaninezpp_FDAGF/yaleA_3view.mat'),('LMVSC_Handwritten','sckangz_LMVSC/Handwritten_numerals.mat'),('UDBGL_OutScene','huangdonghere_UDBGL/data_OutScene.mat')]
for name,src in inputs:
 p=DATA/(name+'.mat')
 if p.exists():continue
 source=ROOT.parent/'ext'/src
 try:z=sio.loadmat(source);shutil.copy2(source,p)
 except NotImplementedError:
  values={}
  with h5py.File(source) as f:
   for key in f:
    if key.startswith('#'):continue
    arr=f[key][()].T
    if arr.dtype==object:
     out=np.empty(arr.shape,object)
     for idx in np.ndindex(arr.shape):out[idx]=f[arr[idx]][()].T
     arr=out
    values[key]=arr
  sio.savemat(p,values)
registry=dict(FDAGF=dict(paper_ACC=89.09,source='https://changwangzhang.github.io/files/2023-aaai-fdagf.pdf',dataset='author YaleA, 165 samples, 3 views',config=dict(alpha=1000,lambda_=10,R=4),protocol='Unmodified author algorithm and demo preprocessing, deterministic seed 5489'),LMVSC=dict(paper_ACC=91.65,source='https://cdn.aaai.org/ojs/5867/5867-13-9092-1-10-20200513.pdf',table=4,config=dict(m=10,alpha=[.001,.01,.1,1,10]),protocol='Paper explicitly identifies m=10 as best on Handwritten; evaluate all five paper alpha values with unmodified lmv and Octave quadprog'),UDBGL=dict(paper_ACC=67.78,source='https://arxiv.org/pdf/2209.04187',table='IV',config=dict(m=8,alpha=.001,beta=.00001),protocol='Unmodified UDBGL and author OutScene demo settings; graphconncomp supplied via exact symmetric connected components; internal fixed seed 5489'))
p=OUT/'REGISTERED_more.json'
if not p.exists():p.write_text(json.dumps(registry,indent=2))
# graphconncomp is a MATLAB Bioinformatics Toolbox operation. For the symmetric
# adjacency constructed by UDBGL, diagonal-augmented DM decomposition gives components.
(SHIM/'graphconncomp.m').write_text("function [nc,y]=graphconncomp(A)\nassert(issparse(A));assert(nnz(spones(A)-spones(A'))==0);n=size(A,1);[p,q,r,s]=dmperm(A+speye(n));nc=length(r)-1;y=zeros(1,n);for j=1:nc,y(p(r(j):r(j+1)-1))=j;end\nend\n")
def fdagf():
 code=f"addpath(genpath('{EXT/'FDAGF'}'));load('{DATA/'FDAGF_YaleA.mat'}');Y=Y(:);nv=length(X);k=numel(unique(Y));numanchor=(1:4)*k;Xnor=cell(nv,1);H=cell(nv,4);for v=1:nv,nor=mapstd(X{{v}}',0,1);for j=1:4,rand('twister',5489);[~,anc]=litekmeans(nor',numanchor(j),'MaxIter',100,'Replicates',10);H{{v,j}}=anc';end;Xnor{{v}}=nor;end;L=algorithm(Xnor,Y,H,1000,10,numanchor)';save('-v7','@OUT@','L','Y');"
 metrics_summary('FDAGF',octave('FDAGF',code),89.09,'mean')
def lmvsc():
 labs=[];Y=None
 for alpha in [.001,.01,.1,1,10]:
  tag='LMVSC_alpha'+str(alpha);code=f"addpath(genpath('{EXT/'LMVSC'}'));load('{DATA/'LMVSC_Handwritten.mat'}');X=reshape(data,1,[]);Y=labels(:);k=numel(unique(Y));H=cell(1,length(X));for v=1:length(X),rand('twister',5489);[~,H{{v}}]=litekmeans(X{{v}},k,'MaxIter',100,'Replicates',10);end;[U,ids]=lmv(X,Y,H,{alpha});L=ids(:)';save('-v7','@OUT@','L','Y');"
  z=octave(tag,code);metrics_summary(tag,z,91.65,'mean')
  if z is not None:labs.append(z['L']);Y=z['Y']
 if len(labs)==5:(OUT/'LMVSC').mkdir(exist_ok=True);metrics_summary('LMVSC',dict(L=np.concatenate(labs),Y=Y),91.65,'max',dict(config_selection='best of five paper alpha values; m=10 identified by paper'))
def udbgl():
 code=f"addpath(genpath('{EXT/'UDBGL'}'));load('{DATA/'UDBGL_OutScene.mat'}');Y=Y(:);k=numel(unique(Y));L=UDBGL(X,k,k,.001,.00001)';save('-v7','@OUT@','L','Y');"
 metrics_summary('UDBGL',octave('UDBGL',code),67.78,'mean')
if __name__=='__main__':
 import argparse
 from queue_dependency import wait_for_process
 ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);a=ap.parse_args();wait_for_process(a.after_pid,'published_calibration.py')
 for fun in [fdagf,lmvsc,udbgl]:fun()

 if __name__=='__main__':(OUT/'more_queue_finished.json').write_text(json.dumps(dict(completed_at=time.time())))
