"""Aggregate registered stress tests and symmetric global-configuration controls."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,sys,csv,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';sys.path.insert(0,str(ROOT/'DUET'))
from duet import ops
from global_configuration_cells import comparable
T=R/'tables'
def save(name,rows):
 if not rows:return
 with open(T/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def rd(p):return json.loads(p.read_text())
# Global selection is supervised on the same exposed benchmark for every method.
rows=[];by=collections.defaultdict(list)
for p in (R/'raw/protocol').glob('*.json'):r=rd(p);by[r['method']].append(r)
for method,records in by.items():
 for field,kind in [('grid_single','single'),('grid_consensus','ten_seed')]:
  complete,cells,common,availability=comparable(records,field)
  if not complete or not common:continue
  best=max(sorted(common),key=lambda c:np.mean([d[c]['metrics'][0] for d in cells]));M=np.array([d[best]['metrics'] for d in cells]);D=[rd(ROOT/'DUET_results/raw/main'/(r['dataset']+'.json'))['mean'][0] for r in complete]
  rows.append(dict(method=method,aggregation=kind,n=len(complete),common_configs=len(common),config=best,ACC=M[:,0].mean(),NMI=M[:,1].mean(),ARI=M[:,2].mean(),DUET_ACC=np.mean(D),selection='mean development ACC; fixed configuration identity, not ordinal index',availability=availability,datasets=json.dumps([r['dataset'] for r in complete])))
# DUET's symmetric three-configuration global selection uses full fused readouts.
names=sorted(p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json'))
for method,folders in [('DUET',['main','grid/ru','grid/zs-zu'])]:
 choices={tag:[rd(ROOT/'DUET_results/raw'/tag/(n+'.json'))['mean'] for n in names] for tag in folders};tag=max(folders,key=lambda t:np.mean(choices[t],0)[0]);M=np.mean(choices[tag],0);rows.append(dict(method=method,aggregation='full fused',n=len(names),common_configs=3,config=tag,ACC=M[0],NMI=M[1],ARI=M[2],DUET_ACC=np.mean(choices['main'],0)[0],selection='mean development ACC'))
# CVSP original full-grid single fits on the same complete 46 tasks.
cells=[]
for n in names:
 r=rd(ROOT/'DUET_results/raw/baselines/cvsp'/(n+'.json'));cells.append(r)
keys=lambda c:json.dumps({k:c[k] for k in ['m_mult','gamma','lam']},sort_keys=True)
# Metric field names are read from the released grid schema.
cv=[]
for r in cells:
 d={keys(c):c.get('metrics',c.get('mean',c.get('M'))) for c in r['grid']};cv.append(d)
if cv and all(all(v is not None for v in d.values()) for d in cv):
 common=set.intersection(*[set(d) for d in cv]);tag=max(sorted(common),key=lambda t:np.mean([d[t][0] for d in cv]));M=np.mean([d[tag] for d in cv],0);rows.append(dict(method='CVSP',aggregation='single',n=len(cv),common_configs=len(common),config=tag,ACC=M[0],NMI=M[1],ARI=M[2],selection='mean development ACC'))
save('global_configuration_symmetric',rows)
noise=[]
for p in (R/'raw/noise_weighting').glob('*_s10_o0.json'):
 r=rd(p);name,count=r['dataset'].rsplit('_noise',1)
 for method,v in r['metrics'].items():noise.append(dict(dataset=name,noise_views=int(count),variant=method,ACC=v['mean'][0],NMI=v['mean'][1],ARI=v['mean'][2],DUET_minus_variant=r['metrics']['base']['mean'][0]-v['mean'][0]))
save('noise_weighting_per_dataset',noise)
stress=[]
for p in (R/'raw/shared_nuisance').glob('*_s10_o0.json'):
 r=rd(p);name=r['dataset'];generation=int(name.split('_s')[1].split('_')[0]);strength=int(name.rsplit('_a',1)[1]);z=np.load(p.with_suffix('.npz'));data=np.load(R/'synthetic_data'/(name+'.npz'))
 for mode,m in r['metrics'].items():
  labs=z['pred_'+mode];c=[x for x in r['cert'] if x['mode']==mode]
  stress.append(dict(generation=generation,strength=strength,variant=mode,ACC=m['mean'][0],nuisance_ACC=100*np.mean([ops.acc(data['nuisance'],v) for v in labs]),mean_NMI=np.mean([x['NMI'] for x in c]) if c else '',hidden_J=np.mean([(1+x['A'])/2-x['R'] for x in c]) if c else ''))
save('shared_nuisance_per_generation',stress)
print('extended analysis',len(rows),'global configurations',len(noise),'noise weights',len(stress),'stress variants')
