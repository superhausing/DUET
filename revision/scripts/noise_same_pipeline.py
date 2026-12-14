"""Apply the registered four-geometry baseline protocol to the existing noise suite."""
from pathlib import Path
import os,sys,json,time,hashlib,subprocess,argparse,concurrent.futures
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision'
NAMES=['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia']
METHODS=['coem','cvsp'];OUT=R/'raw/noise_pipeline';OUT.mkdir(exist_ok=True)

def run(cell):
 method,name,count=cell;tag=f'{name}_noise{count}';dest=OUT/method/tag
 if (dest/'summary.json').exists():return method,tag,'complete'
 env=dict(os.environ,DUET_DATA=str(R/'noise_data'),DUET_REVISION_PIPELINE_OUT=str(OUT))
 with (R/'logs'/f'noise_pipeline_{method}_{tag}.log').open('a') as log:
  p=subprocess.run([sys.executable,str(Path(__file__).with_name('pipeline_controls.py')),
                    '--method',method,'--data',tag],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 status='complete' if (dest/'summary.json').exists() else f'incomplete, returncode={p.returncode}'
 print(method,tag,status,flush=True);return method,tag,status

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);a=ap.parse_args();assert 1<=a.workers<=2
 registry=OUT/'REGISTERED.json'
 if not registry.exists():
  inputs=[]
  for name in NAMES:
   for count in [1,2]:
    path=R/'noise_data'/f'{name}_noise{count}.npz'
    inputs.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  registry.write_text(json.dumps(dict(registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
   datasets=NAMES,noise_levels=[0,1,2],methods=METHODS,new_conditions=24,
   clean_conditions='Reuse the existing complete shared-input baseline and DUET mechanism fits.',
   inputs=inputs,seeds=list(range(10)),geometries=['zs','zu','ru','auto'],
   coem='Same spherical co-EM as the primary pipeline control, including required row normalization.',
   cvsp=dict(m='min(2*k,n//2)',gamma=100,lam=100,alignPara=10000),
   aggregation='Same embedding/partition consensus as each primary shared-input baseline; seed 4242.',
   duet_reference='Same previously fitted clean/noisy DUET representations used for all weighting controls.',
   source_sha256=hashlib.sha256(Path(__file__).with_name('pipeline_controls.py').read_bytes()).hexdigest(),
   purpose='Separate input-pipeline robustness from the additional fusion-model contribution.',
   selection='No label-based configuration selection; all 24 new conditions retained.'),indent=2)+'\n')
 cells=[(method,name,count) for method in METHODS for name in NAMES for count in [1,2]]
 with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
  for result in pool.map(run,cells):print('queue',result,flush=True)
