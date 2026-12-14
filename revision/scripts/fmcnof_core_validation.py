"""Compare official FMCNOF script and functional port at identical random states.

Only the script wrapper, seed reset and output capture change. Optimization
statements and every native helper remain unmodified. This checks numerical
equivalence, separately from calibration against original published scores.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import hashlib,json,subprocess,time,sys
import numpy as np
import scipy.io as sio
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision'
OUT=R/'raw/fmcnof_validation';OUT.mkdir(exist_ok=True)
EXT=R/'external/FMCNOF';PORT=ROOT/'DUET/baselines/octave/fmcnof/fmcnof_x.m'
sys.path.insert(0,str(ROOT/'DUET'))
from duet import ops

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    source=(EXT/'main.m').read_text(encoding='latin1')
    start=source.index('viewcell=X;');end=source.index('[ACC,NMI,Purity]')
    body=source[start:end]
    assert body.count('for II=1:5')==1
    body=body.replace('for II=1:5',"rand('twister',seed);randn('state',seed);")
    wrapper="function out=official_one(X,Y,seed)\n"+body+"\nout.labels=ind;out.F=F;out.J=J;out.alpha=alphaV;out.centers=cluster_centers;\nend\n"
    (OUT/'official_one.m').write_text(wrapper,encoding='latin1')
    with np.load(ROOT/'data/npz/Dermatology.npz') as data:
        X=np.empty((1,int(data['V'])),object)
        for i in range(X.shape[1]):X[0,i]=np.asarray(data[f'X{i}'],dtype=float)
        sio.savemat(OUT/'Dermatology.mat',dict(X=X,Y=data['y'].reshape(-1,1)))
    datasets={'YaleA_author':R/'calibration_data/FDAGF_YaleA.mat','Dermatology':OUT/'Dermatology.mat'}
    registered=dict(seeds=list(range(10)),datasets={k:str(v.relative_to(ROOT)) for k,v in datasets.items()},
                    compared=['labels','F','J','alpha','centers'],m='k+3 (official default)',
                    source_sha256=digest(EXT/'main.m'),port_sha256=digest(PORT),wrapper_sha256=digest(OUT/'official_one.m'),
                    instrumentation='Remove clear/clc and outer five-repeat reporting loop; inject identical rand/randn seeds; capture final arrays. All optimization and helper statements retained.',
                    scope='Official-script/function numerical equivalence, not a published-score reproduction.')
    (OUT/'REGISTERED.json').write_text(json.dumps(registered,indent=2))
    checks=[]
    for name,path in datasets.items():
        out=OUT/(name+'_outputs.mat')
        if not out.exists():
            code=f"pkg load statistics;warning('off','all');addpath('{EXT}');addpath('{R/'raw/published_calibration/shims'}');addpath('{PORT.parent}');addpath('{OUT}');load('{path}');X=reshape(X,1,[]);k=numel(unique(Y));native=cell(10,1);ported=cell(10,1);for seed=0:9,evalc('native{{seed+1}}=official_one(X,Y,seed);');evalc('ported{{seed+1}}=fmcnof_x(X,Y,k+3,seed,struct());');end;save('-v7','{out}','native','ported','Y');"
            script=OUT/(name+'_run.m');script.write_text(code+'\n');t=time.time()
            p=subprocess.run(['octave','--quiet',str(script)],capture_output=True,text=True,timeout=900)
            (OUT/(name+'_run.log')).write_text(p.stdout+p.stderr)
            (OUT/(name+'_timing.json')).write_text(json.dumps(dict(seconds=time.time()-t,returncode=p.returncode)))
            p.check_returncode()
        z=sio.loadmat(out,squeeze_me=True,struct_as_record=False)
        y=np.unique(z['Y'],return_inverse=True)[1];labels=[];metrics=[]
        for seed,(a,b) in enumerate(zip(np.atleast_1d(z['native']),np.atleast_1d(z['ported']))):
            differences={key:float(np.max(abs(np.asarray(getattr(a,key))-np.asarray(getattr(b,key))))) for key in registered['compared']}
            assert all(np.isfinite(v) for v in differences.values())
            row=dict(dataset=name,seed=seed,max_abs_differences=differences,
                     passed=all(v==0. for v in differences.values()))
            checks.append(row);labels.append(np.asarray(a.labels,dtype='int16'));metrics.append(100*np.asarray(ops.metrics(y,a.labels)))
        np.savez_compressed(OUT/(name+'_predictions.npz'),y=y,L=labels,metrics=metrics)
        print(name,'verified',sum(c['passed'] for c in checks if c['dataset']==name),'/10',flush=True)
    result=dict(passed=all(c['passed'] for c in checks),checks=checks,registered=registered,
                maximum_difference=max(v for c in checks for v in c['max_abs_differences'].values()),
                files={str(p.relative_to(ROOT)):digest(p) for p in [EXT/'main.m',PORT,*sorted(EXT.glob('*.m'))]})
    (OUT/'validation.json').write_text(json.dumps(result,indent=2))
    assert result['passed'],result
    print('FMCNOF independent native-script comparisons passed:',len(checks))

if __name__=='__main__':main()
