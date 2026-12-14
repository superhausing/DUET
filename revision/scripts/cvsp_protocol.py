"""Refit the single-run oracle winner for 10 seeds on all 46 tasks.
Also evaluate the full 48-config x 10-seed grid on six prespecified domains.
Configuration choices are explicitly supervised protocol diagnostics, not deployment.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'));sys.path.insert(0,str(ROOT/'DUET/baselines/cvsp'));os.environ.setdefault('DUET_DATA',str((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')))
import torch,numpy as np
from duet import load,standardize,ops
import cvsp_core as core
torch.set_num_threads(2);OUT=ROOT/'revision/raw/cvsp_protocol';OUT.mkdir(exist_ok=True)
FULL=['BBCSport','Cora','Wikipedia','Dermatology','CCV','MSRCv1']
def cfgkey(c):return (c['m_mult'],c['gamma'],c['lam'])
def run(name):
 dest=OUT/name;dest.mkdir(exist_ok=True)
 if (dest/'summary.json').exists():return
 old=json.loads((ROOT/'DUET_results/raw/baselines/cvsp'/(name+'.json')).read_text());winner=cfgkey(old['O_config']);default=(2,100.,100.);allcfg=sorted({cfgkey(c) for c in old['grid']}) if name in FULL else sorted({winner,default})
 X,y=load(name);k=int(y.max()+1);Xs=[core.T(standardize(x)) for x in X];t=time.time();Us={c:[] for c in allcfg};ls={c:[] for c in allcfg}
 for s in range(10):
  for b in sorted({c[0] for c in allcfg}):
   configs=[c for c in allcfg if c[0]==b];p=dest/f'b{b}_s{s}.npz'
   if p.exists():
    z=np.load(p);u=z['U'];l=z['L']
   else:
    prep=core.SeedPrep(Xs,k,min(b*k,len(y)//2),s,qp_kw=dict(max_iter=3000,tol=1e-6));us=[];labs=[]
    # Calling one config at a time preserves identical readout RNG to the single-config refit.
    for c in configs:
     r=core.run_family(prep,'cvspR',dict(gammas=[c[1]],lambdas=[c[2]],alignPara=1e4));us.append(core.rownorm(r['U'][0].float()).cpu().numpy());labs.append(r['L'][0]);del r
    u=np.array(us);l=np.array(labs,dtype='int16');np.savez_compressed(p,U=u,L=l,configs=np.array(configs));del prep
   for i,c in enumerate(configs):Us[c].append(u[i]);ls[c].append(l[i])
   print(name,s,b,'done',flush=True)
 cells=[];labels={}
 for index,c in enumerate(allcfg):
  E=torch.cat([ops.T(u) for u in Us[c]],1);pred=ops.kmeans(E,k,n_init=10,gen=torch.Generator(device=ops.DEV).manual_seed(4242)).cpu().numpy();M=100*np.array([ops.metrics(y,l) for l in ls[c]])
  cells.append(dict(index=index,m_mult=c[0],gamma=c[1],lam=c[2],single_mean=M.mean(0).tolist(),single_seed0=M[0].tolist(),consensus=(100*np.array(ops.metrics(y,pred))).tolist()));labels[f'c{index}']=pred;del E
 np.savez_compressed(dest/'predictions.npz',y=y,**labels)
 result=dict(dataset=name,full_grid=name in FULL,config_count=len(cells),seeds=list(range(10)),cells=cells,default=next(c for c in cells if cfgkey(c)==default),single_winner_refit=next(c for c in cells if cfgkey(c)==winner),historical_oracle=old['O'],oracle_after_consensus=max(cells,key=lambda c:c['consensus'][0]) if name in FULL else None,seconds=time.time()-t)
 (dest/'summary.json').write_text(json.dumps(result,indent=1));print('DONE',name,result['single_winner_refit']['consensus'],flush=True)
if __name__=='__main__':
 names=FULL+[p.stem for p in sorted((ROOT/'DUET_results/raw/main').glob('*.json')) if p.stem not in FULL]
 for name in names:run(name)
