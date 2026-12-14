"""Condition-level completion inventory, including partial seeds and recorded failures."""
from pathlib import Path
import json,csv
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';RAW=R/'raw'
names=sorted(p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json'))
rows=[]
def condition(experiment,name,result,checkpoints=(),failures=(),expected=None):
    exists=result.exists();errors=list(failures);points=list(checkpoints)
    status='complete' if exists else 'recorded failure' if errors else 'partial' if points else 'pending'
    rows.append(dict(experiment=experiment,condition=name,status=status,
                     checkpoints=len(points),expected_checkpoints=expected,
                     result=str(result.relative_to(ROOT)),
                     failures=json.dumps([str(p.relative_to(ROOT)) for p in errors])))
for method in ['coem','cvsp','fastmice','scmvc']:
    for name in names:
        d=RAW/'pipeline'/method/name
        condition('same_input_'+method,name,d/'summary.json',d.glob('*_s*.npz'),d.glob('*.error.json'),40)
for folder,count in [('cvsp_matched_budgets',80),('fastmice_native_openblas',10)]:
    for name in names:
        d=RAW/folder/name
        pattern='b*_s*.npz' if folder=='cvsp_matched_budgets' else 's*.npz'
        condition(folder,name,d/'summary.json',d.glob(pattern),d.glob('*.error.json'),count)
for name in ['BDGP','MSRCv1','BBCSport']:
    for noise in [0,1,2]:
        tag=f'{name}_noise{noise}';d=RAW/'mvcan_noise'/tag
        condition('MVCAN_noise',tag,d/'summary.json',d.glob('s*.npz'),d.glob('*.error.json'),10)
for method in ['coem','cvsp']:
    for name in ['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia']:
        for count in [1,2]:
            tag=f'{name}_noise{count}';d=RAW/'noise_pipeline'/method/tag
            condition('noise_same_pipeline',f'{method}/{tag}',d/'summary.json',d.glob('*_s*.npz'),d.glob('*.error.json'),40)
for name in ['100Leaves','Caltech101-20','ProteinFold']:
    d=RAW/'compression_stability'/name
    condition('compression_stability',name,d/'summary.json',d.glob('seed_*.npz'),expected=5)
for name in names:
    condition('mechanisms',name,RAW/'mechanisms'/f'{name}_s10_o0.json',
              (RAW/'mechanisms/_fit_checkpoints').glob(f'{name}_s10_o0_*/*.pt'),expected=30)
for offset in [100,200]:
    for method in ['coem','cvsp']:
        for name in ['BBCSport','Cora','Wikipedia','Dermatology','CCV','MSRCv1']:
            d=RAW/'paired_seed_blocks'/f'block_{offset}'/method/name
            condition('paired_seed_blocks',f'{method}/{name}/{offset}',d/'summary.json',d.glob('*_s*.npz'),d.glob('*.error.json'),40)
for name in ['MSRCv1','Dermatology','BBCSport','Yale','3Sources','Handwritten','Caltech101-20','Wikipedia']:
    p=RAW/'simplemkkm'/(name+'.json')
    condition('SimpleMKKM',name,p)
    if p.exists() and json.loads(p.read_text()).get('status')!='complete':
        rows[-1]['status']='recorded failure'
    p=RAW/'comic_known_k'/(name+'.json')
    condition('COMIC_known_k',name,p)
    if p.exists() and json.loads(p.read_text()).get('status')!='complete':
        rows[-1]['status']='recorded failure'
d=RAW/'scmvc_budget_completion/CIFAR10'
if (d/'REGISTERED.json').exists():
    condition('SCMVC_extended_budget','CIFAR10',d/'summary.json',d.glob('*_s*.npz'),d.glob('*.error.json'),40)
with open(R/'tables/execution_inventory.csv','w') as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
counts={}
for row in rows:
    key=row['experiment'];counts.setdefault(key,{})
    counts[key][row['status']]=counts[key].get(row['status'],0)+1
(R/'EXECUTION_INVENTORY.json').write_text(json.dumps(counts,indent=2))
print('Condition inventory:',counts)
