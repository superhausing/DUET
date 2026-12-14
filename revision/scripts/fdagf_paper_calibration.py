"""Follow-up to the demo mismatch: complete paper grid with 50 independent fits.
No benchmark setting is changed. All grid means and all repetitions are retained.
"""
from published_calibration import *
import argparse
from queue_dependency import wait_for_process
registry=dict(method='FDAGF',dataset='author YaleA',paper_ACC=89.09,source='https://changwangzhang.github.io/files/2023-aaai-fdagf.pdf',table=2,alpha=[1e-5,.1,10,1000],lambda_=[10,1000,100000],R=4,seeds=list(range(50)),reason='The original fixed-seed demo gave 78.18 ACC. This diagnostic extension tests the paper grid and averages 50 independent initializations/readouts; it retains the demo output separately.',protocol='Author optimization unchanged; replace the hard-coded random reset by an explicit trial seed in both anchor initialization and final readout. Each native kmeans call retains its 10 restarts. Select the highest mean ACC across the 12 paper cells, never a best seed.')
p=OUT/'REGISTERED_fdagf_followup.json'
if not p.exists():p.write_text(json.dumps({'FDAGF_paper_grid':registry},indent=2))
source=(EXT/'FDAGF/algorithm.m').read_text();adapted=source.replace('function [labels] = algorithm(X,y,A,alpha,lmd,numanchor)','function [labels] = algorithm_seed(X,y,A,alpha,lmd,numanchor,seed)').replace("rand('twister',5489)","rand('twister',seed)")
assert adapted!=source
(SHIM/'algorithm_seed.m').write_text(adapted)
def run():
 cells=[]
 for alpha in registry['alpha']:
  for lam in registry['lambda_']:
   tag=f'FDAGF_repeat_a{alpha}_l{lam}';d=OUT/tag;d.mkdir(exist_ok=True)
   code=f"addpath(genpath('{EXT/'FDAGF'}'));load('{DATA/'FDAGF_YaleA.mat'}');Y=Y(:);k=numel(unique(Y));nv=length(X);numanchor=(1:4)*k;Xnor=cell(nv,1);for v=1:nv,Xnor{{v}}=mapstd(X{{v}}',0,1);end;L=zeros(50,numel(Y));times=zeros(50,1);for seed=0:49,file=sprintf('{d}/s%02d.mat',seed);if exist(file,'file'),z=load(file);L(seed+1,:)=z.lab;times(seed+1)=z.seconds;continue;end;tic;randn('state',seed);H=cell(nv,4);for v=1:nv,for j=1:4,rand('twister',seed);[~,anc]=litekmeans(Xnor{{v}}',numanchor(j),'MaxIter',100,'Replicates',10);H{{v,j}}=anc';end;end;lab=algorithm_seed(Xnor,Y,H,{alpha},{lam},numanchor,seed)';seconds=toc;save('-v7',file,'lab','seconds');L(seed+1,:)=lab;times(seed+1)=seconds;disp(file);fflush(stdout);end;save('-v7','@OUT@','L','Y','times');"
   z=octave(tag,code,7200);metrics_summary(tag,z,89.09,'mean',dict(alpha=alpha,lambda_=lam,scope='50 independent complete fits'))
   if z is not None:cells.append((json.loads((d/'summary.json').read_text())['ACC'],tag,z))
 if len(cells)==12:
  best=max(cells,key=lambda row:row[0]);(OUT/'FDAGF_paper_grid').mkdir(exist_ok=True);metrics_summary('FDAGF_paper_grid',best[2],89.09,'mean',dict(selected_config=best[1],grid_cells=12,scope='best mean over full paper grid; each mean uses all 50 trials'))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--after-pid',type=int);a=ap.parse_args();wait_for_process(a.after_pid,'simplemkkm_control.py');run()
