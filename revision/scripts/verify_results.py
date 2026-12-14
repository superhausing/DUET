"""Recompute reported metrics from released predictions; CPU-only, no fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'))
from duet import ops
R=ROOT/'revision';checks=[];errors=[];teacher_checks=[]
input_labels={};metadata_cache={};checked_input_label_files=set()
def check(p,tag,expected,pred,y,expected_std=None):
 labs=np.asarray(pred);labs=labs[None,:] if labs.ndim==1 else labs
 y=np.asarray(y).reshape(-1)
 if p.suffix=='.json':
  if p not in metadata_cache:metadata_cache[p]=json.loads(p.read_text())
  name=metadata_cache[p].get('dataset','')
  if '_noise' in name:name=name.rsplit('_noise',1)[0]
  source=ROOT/'data/npz'/(name+'.npz')
  if source.is_file():
   if name not in input_labels:
    with np.load(source) as supplied:input_labels[name]=supplied['y'].copy()
   assert np.array_equal(y,input_labels[name]),(p,tag,'saved sample labels differ from released input order')
   checked_input_label_files.add(str(p.relative_to(ROOT)))
 assert labs.ndim==2 and labs.shape[1]==len(y) and len(labs)>0,(p,tag,labs.shape,y.shape)
 assert np.isfinite(labs).all() and np.isfinite(y).all(),(p,tag,'nonfinite labels')
 assert np.equal(labs,np.floor(labs)).all(),(p,tag,'nonintegral cluster labels')
 scores=100*np.asarray([ops.metrics(y,l) for l in labs])
 actual=scores.mean(0);expected=np.asarray(expected)
 assert expected.shape==(3,) and np.isfinite(expected).all() and np.isfinite(scores).all(),(p,tag,'nonfinite metrics')
 diff=float(np.max(np.abs(actual-expected)));row=dict(file=str(p.relative_to(ROOT)),variant=tag,max_metric_difference=diff)
 checks.append(row)
 if diff>1e-6:errors.append(row)
 if expected_std is not None:
  expected_std=np.asarray(expected_std)
  assert expected_std.shape==(3,) and np.isfinite(expected_std).all(),(p,tag,'invalid standard deviation')
  diff=float(np.max(np.abs(scores.std(0)-expected_std)))
  row=dict(file=str(p.relative_to(ROOT)),variant=tag+' population standard deviation',max_metric_difference=diff)
  checks.append(row)
  if diff>1e-6:errors.append(row)
for folder in ['mechanisms','heldout/mechanisms','shared_nuisance','noise_weighting']:
 for p in (R/'raw'/folder).glob('*_s10_o*.json'):
  r=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'))
  for tag,m in r['metrics'].items():check(p,tag,m['mean'],z['pred_'+tag],z['y'],m.get('std'))
  # Validate the teacher diagnostics and the weights used in the mechanism plots
  # against released teacher partitions, independently of the final predictions.
  teachers={mode:z['teachers_'+mode] for mode in r['modes']}
  agreement={mode:np.full(labs.shape[:2],np.nan) for mode,labs in teachers.items()}
  maximum=0.
  for cell in r['cert']:
   mode=cell['mode'];index=r['budgets'].index(cell['budget'])*r['seeds']+cell['seed']-r['seed_offset'];g=cell['geometry']
   a,b=teachers[mode][index,g]
   actual=np.array([(ops.acc(z['y'],a)+ops.acc(z['y'],b))/2,ops.acc(a,b),ops.nmi(a,b)])
   expected=np.array([cell['R'],cell['A'],cell['NMI']])
   assert np.isfinite(actual).all() and np.isfinite(expected).all(),(p,'nonfinite teacher diagnostic')
   maximum=max(maximum,float(np.max(abs(actual-expected))))
   agreement[mode][index,g]=actual[2]
  weight_error=0.
  for mode,a in agreement.items():
   assert np.isfinite(a).all(),(p,mode,'missing teacher diagnostic')
   weight=np.exp((a-a.max(1,keepdims=True))/.1);weight/=weight.sum(1,keepdims=True)
   recorded=np.asarray(r['weights'][mode]);assert weight.shape==recorded.shape and np.isfinite(recorded).all(),(p,mode,'invalid weights')
   weight_error=max(weight_error,float(np.max(abs(weight-recorded))))
  row=dict(file=str(p.relative_to(ROOT)),teacher_pairs=len(r['cert']),
           max_teacher_diagnostic_difference=maximum,max_weight_difference=weight_error)
  teacher_checks.append(row)
  if maximum>1e-7 or weight_error>1e-7:errors.append(row)
for folder in ['pipeline','noise_pipeline','heldout/pipeline',*[str(p.relative_to(R/'raw')) for p in (R/'raw/paired_seed_blocks').glob('block_*')]]:
 for p in (R/'raw'/folder).glob('*/*/summary.json'):
  r=json.loads(p.read_text());z=np.load(p.parent/'predictions.npz');check(p,'consensus',r['uniform_consensus'],z['consensus'],z['y'])
for folder in ['graph_filter','smc','amgl','comic','simplemkkm']:
 for p in (R/'raw'/folder).glob('*.json'):
  r=json.loads(p.read_text())
  if 'dataset' not in r or r.get('status')=='failed' or not p.with_suffix('.npz').exists():continue
  z=np.load(p.with_suffix('.npz'));tag='consensus' if 'consensus' in z else 'L';expected=r.get('consensus',r.get('metrics'))
  if expected is not None:check(p,tag,expected,z[tag],z['y'],r.get('std') if tag=='L' else None)
extended_budget_checks=[]
for p in (R/'raw/scmvc_budget_completion').glob('*/summary.json'):
 r=json.loads(p.read_text());z=np.load(p.parent/'predictions.npz')
 check(p,'extended-cap consensus',r['uniform_consensus'],z['consensus'],z['y'])
 assert r['budget_seconds_per_fit']==1800 and r['primary_budget_seconds_per_fit']==900
 registry=json.loads((p.parent/'REGISTERED.json').read_text())
 for source in registry['sources']:
  digest=hashlib.sha256()
  with (ROOT/source['path']).open('rb') as f:
   for block in iter(lambda:f.read(8<<20),b''):digest.update(block)
  assert digest.hexdigest()==source['sha256'],source['path']
 assert z['L'].shape==(40,len(z['y']))
 primary=R/'raw/pipeline/scmvc'/r['dataset']
 assert json.loads((primary/'zs_s3.error.json').read_text())==registry['primary_failure']
 for gi,g in enumerate(['zs','zu','ru','auto']):
  for seed in range(10):
   target=p.parent/f'{g}_s{seed}.npz'
   with np.load(target) as fitted:
    assert np.array_equal(fitted['L'],z['L'][10*gi+seed])
    if 'reused_primary' in fitted:
     source=primary/str(fitted['reused_primary'])
     assert hashlib.sha256(source.read_bytes()).hexdigest()==str(fitted['source_sha256'])
     with np.load(source) as original:assert np.array_equal(original['L'],fitted['L'])
    elif 'reused_from' in fitted:
     with np.load(p.parent/str(fitted['reused_from'])) as original:assert np.array_equal(original['L'],fitted['L'])
  check(p,f'{g} single-seed mean',r['geometries'][gi]['single_mean'],z['L'][10*gi:10*gi+10],z['y'])
 extended_budget_checks.append(dict(dataset=r['dataset'],slots=40,primary_failure_preserved=True,sources=len(registry['sources'])))
for p in (R/'raw/mvcan_noise').glob('*/summary.json'):
 r=json.loads(p.read_text());z=np.load(p.parent/'predictions.npz');check(p,'consensus',r['consensus'],z['consensus'],z['y'])
for p in (R/'raw/comic_known_k').glob('*.json'):
 r=json.loads(p.read_text())
 if r.get('status')!='complete':continue
 z=np.load(p.with_suffix('.npz'));check(p,'native',r['native_metrics'],z['native'],z['y']);check(p,'known k',r['known_k_metrics']['mean'],z['L'],z['y'],r['known_k_metrics']['std'])
for folder in ['fastmice_native_openblas','cvsp_matched_budgets']:
 for p in (R/'raw'/folder).glob('*/summary.json'):
  r=json.loads(p.read_text());z=np.load(p.parent/'predictions.npz');check(p,'consensus',r['consensus'],z['consensus'],z['y'])
for folder in ['cpu_reference','ann']:
 for p in (R/'raw'/folder).glob('*.json'):
  if not p.with_suffix('.npz').exists():continue
  r=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'));expected=r['metrics']['mean'] if 'metrics' in r else r['mean'];check(p,'readout mean',expected,z['L'],z['y'],r['metrics'].get('std') if 'metrics' in r else r.get('std'))
for p in (R/'raw/sensitivity').glob('*/*.json'):
 r=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'));check(p,'readout mean',r['mean'],z['L'],z['y'],r.get('std'))
for p in (R/'raw/noise_controls').glob('*.json'):
 r=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'));tag='L' if r['method']=='DUET' else 'consensus';check(p,tag,r['metrics']['mean'],z[tag],z['y'])
for p in (R/'raw/cvsp_protocol').glob('*/summary.json'):
 r=json.loads(p.read_text());z=np.load(p.parent/'predictions.npz')
 for cell in r['cells']:
  key='c'+str(cell['index']);check(p,key,cell['consensus'],z[key],z['y'])
for p in (R/'raw/protocol').glob('*.json'):
 r=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'))
 for cell in r.get('grid_consensus',[]):
  key='consensus_'+str(cell['index'])
  if key in z:check(p,key,cell['metrics'],z[key],z['y'])
compression_source_checks=[]
for p in (R/'raw/compression').glob('*.json'):
 r=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'))
 import torch
 source=R/'raw/compression_inputs'/(r['dataset']+'.pt')
 fitted=torch.load(source,map_location='cpu',weights_only=False)
 embedding=fitted['E'].contiguous().numpy()
 digest=hashlib.sha256(embedding.tobytes()).hexdigest()
 assert digest==r['source_tensor_sha256'] and embedding.shape==(r['n'],r['original_dimensions'])
 assert np.isfinite(embedding).all() and np.array_equal(fitted['y'],z['y'])
 assert embedding.nbytes==r['embedding_bytes'] and 0<r['retained_Frobenius_energy']<=1
 assert r['compressed_bytes']==r['n']*r['compressed_dimensions']*embedding.dtype.itemsize
 compression_source_checks.append(dict(dataset=r['dataset'],sha256=digest,shape=list(embedding.shape),finite=True))
 del fitted,embedding
 for tag,key in [('baseline','baseline'),('projected','projected_US'),('unit','unit_U')]:check(p,tag,r[key]['mean'],z[tag],z['y'],r[key].get('std'))
for p in (R/'raw/compression_stability').glob('*/summary.json'):
 r=json.loads(p.read_text())
 assert r['projection_seeds']==list(range(20261129,20261134)) and len(r['cells'])==5
 source=json.loads((R/'raw/compression'/(r['dataset']+'.json')).read_text())
 assert r['source_tensor_sha256']==source['source_tensor_sha256']
 for c in r['cells']:
  z=np.load(p.parent/f"seed_{c['seed']}.npz")
  assert c['source_tensor_sha256']==r['source_tensor_sha256']
  for key,variant in [('projected','projected_US'),('unit','unit_U')]:
   check(p,f"projection {c['seed']} {variant}",c[variant]['mean'],z[key],z['y'],c[variant]['std'])
for p in (R/'raw/published_calibration').glob('*/summary.json'):
 r=json.loads(p.read_text());z=np.load(p.parent/'predictions.npz');check(p,'readout mean',r['single_readout_mean'],z['L'],z['y'],r.get('single_readout_std'))
 actual=np.array([ops.metrics(z['y'],l) for l in z['L']])*100
 for j,m in enumerate(z['metrics']):check(p,'readout '+str(j),m,z['L'][j],z['y'])
 selected=float(actual[:,0].max() if r['selection']=='max' else actual[:,0].mean())
 diff=abs(selected-r['ACC']);row=dict(file=str(p.relative_to(ROOT)),variant='registered ACC aggregation',max_metric_difference=diff);checks.append(row)
 if diff>1e-6:errors.append(row)
core_checks=[]
for p in (R/'raw/fmcnof_validation').glob('*_outputs.mat'):
 import scipy.io as sio
 native=sio.loadmat(p,squeeze_me=True,struct_as_record=False)
 prediction=np.load(p.with_name(p.name.replace('_outputs.mat','_predictions.npz')))
 for seed,(a,b) in enumerate(zip(np.atleast_1d(native['native']),np.atleast_1d(native['ported']))):
  differences={key:float(np.max(abs(np.asarray(getattr(a,key))-np.asarray(getattr(b,key))))) for key in ['labels','F','J','alpha','centers']}
  assert all(np.isfinite(v) and v==0 for v in differences.values()),(p,seed,differences)
  assert np.array_equal(prediction['L'][seed],a.labels)
  check(p,'FMCNOF native/port seed '+str(seed),prediction['metrics'][seed],prediction['L'][seed],prediction['y'])
  core_checks.append(dict(file=str(p.relative_to(ROOT)),seed=seed,max_abs_differences=differences))
registry_checks=[]
parallel_seed_checks=[]
for p in (R/'raw/parallel_scmvc_seeds').glob('*/*/s*.json'):
 if p.name.endswith('.error.json'):continue
 record=json.loads(p.read_text())
 assert record['source_sha256']==hashlib.sha256((R/'scripts/pipeline_controls.py').read_bytes()).hexdigest()
 if record.get('published') or 'validation_mismatches' in record:
  target=R/'raw/pipeline/scmvc'/record['dataset']/f"{record['geometry']}_s{record['seed']}.npz"
  with np.load(p.with_suffix('.npz')) as staged,np.load(target) as original:
   assert np.array_equal(staged['L'],original['L']),(p,'parallel seed differs from used checkpoint')
  parallel_seed_checks.append(dict(dataset=record['dataset'],geometry=record['geometry'],seed=record['seed'],label_mismatches=0))
for p in (R/'raw/scmvc_budget_completion/future_seeds').glob('*/s*.json'):
 if p.name.endswith('.error.json'):continue
 record=json.loads(p.read_text())
 assert record['source_sha256']==hashlib.sha256((R/'scripts/pipeline_controls.py').read_bytes()).hexdigest()
 assert record['budget_seconds_per_fit']==1800
 if record['published']:
  target=R/'raw/scmvc_budget_completion/CIFAR10'/f"{record['geometry']}_s{record['seed']}.npz"
  with np.load(p.with_suffix('.npz')) as staged,np.load(target) as used:
   assert np.array_equal(staged['L'],used['L'])
  parallel_seed_checks.append(dict(dataset='CIFAR10',geometry=record['geometry'],seed=record['seed'],budget_seconds=1800,label_mismatches=0))
registry=R/'raw/noise_pipeline/REGISTERED.json'
if registry.exists():
 record=json.loads(registry.read_text())
 for item in record['inputs']:
  digest=hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()
  assert digest==item['sha256'],item['path']
  registry_checks.append(dict(path=item['path'],sha256=digest))
 source=R/'scripts/pipeline_controls.py'
 digest=hashlib.sha256(source.read_bytes()).hexdigest()
 assert digest==record['source_sha256'],'Shared-input noise source differs from the registered training source'
 registry_checks.append(dict(path=str(source.relative_to(ROOT)),sha256=digest))
result=dict(checked_metric_vectors=len(checks),checked_teacher_pairs=sum(x['teacher_pairs'] for x in teacher_checks),checked_benchmark_label_files=len(checked_input_label_files),benchmark_label_datasets=sorted(input_labels),compression_source_checks=compression_source_checks,registered_noise_input_and_source_checks=registry_checks,parallel_seed_checks=parallel_seed_checks,errors=errors,checks=checks,teacher_checks=teacher_checks,additional_core_checks=core_checks)
result['extended_budget_checks']=extended_budget_checks
(R/'VALIDATION.json').write_text(json.dumps(result,indent=1));print('Verified metric vectors:',len(checks),'errors:',len(errors));assert not errors,errors
