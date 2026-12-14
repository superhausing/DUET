"""Check duplicate-input caching against independently trained method outputs."""
from pathlib import Path
import json,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'revision'
parser=argparse.ArgumentParser();parser.add_argument('--method',choices=['scmvc','fastmice','cvsp'],default='scmvc');method=parser.parse_args().method
rows=[]
summaries=list((R/'raw/pipeline'/method).glob('*/summary.json'))
if method=='cvsp':summaries+=list((R/'raw/cvsp_matched_budgets').glob('*/summary.json'))
for p in sorted(summaries):
    name=p.parent.name
    audit=R/'raw/mechanisms'/f'{name}_s10_o0.json'
    if not audit.exists():continue
    info=json.loads(audit.read_text());mapping=info['exact_duplicate_map'];v=len(mapping)//4
    geos=['zs','zu','ru','auto']
    for j in range(1,4):
        earlier=next((i for i in range(j) if mapping[i*v:(i+1)*v]==mapping[j*v:(j+1)*v]),None)
        if earlier is None:continue
        prefixes=['b1_','b5_'] if p.parent.parent.name=='cvsp_matched_budgets' else ['']
        for prefix in prefixes:
            for seed in range(10):
                with np.load(p.parent/f'{prefix}{geos[earlier]}_s{seed}.npz') as a,np.load(p.parent/f'{prefix}{geos[j]}_s{seed}.npz') as b:
                    if 'reused_from' in a or 'reused_from' in b:continue
                    mismatch=int(np.count_nonzero(a['L']!=b['L']))
                    difference=float(np.max(abs(a['U']-b['U']))) if method=='cvsp' else 0.
                    rows.append(dict(dataset=name,geometry=geos[j],equivalent_geometry=geos[earlier],
                                     budget_prefix=prefix,seed=seed,label_mismatches=mismatch,
                                     max_embedding_difference=difference))
assert rows and all(r['label_mismatches']==0 for r in rows)
assert all(r['max_embedding_difference']==0 for r in rows)
out=dict(passed=True,independently_trained_pairs=len(rows),
         maximum_label_mismatches=max(r['label_mismatches'] for r in rows),checks=rows,
         maximum_embedding_difference=max(r['max_embedding_difference'] for r in rows),
         scope='Input equality is established by exact post-preprocessing tensor equality in the mechanism audit. Only duplicate deterministic fits of the selected method are cached; all four geometries retain their original consensus multiplicity.')
(R/'docs'/f'{method}_geometry_reuse_validation.json').write_text(json.dumps(out,indent=2)+'\n')
print('Independent',method,'duplicate-input pairs verified:',len(rows))
