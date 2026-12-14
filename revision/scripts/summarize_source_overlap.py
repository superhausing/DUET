"""Count exact pseudo-view overlap and compare teacher diagnostics on matched tasks."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'revision';T=R/'tables'
rows=[]
for p in sorted((R/'raw/mechanisms').glob('*_s10_o0.json')):
    r=json.loads(p.read_text());mapping=r['exact_duplicate_map'];v=len(mapping)//4
    multiplicities=[max(Counter(mapping[g*v+j] for g in range(4)).values()) for j in range(v)]
    auto=[g for g in range(3) if mapping[g*v:(g+1)*v]==mapping[3*v:4*v]]
    rows.append(dict(dataset=r['dataset'],views=v,pseudo_views=len(mapping),
                     unique=r['unique_pseudoviews'],removed=len(mapping)-r['unique_pseudoviews'],
                     unique_geometries=r['unique_geometries'],
                     original_views_with_triplication=sum(m>=3 for m in multiplicities),
                     maximum_same_view_multiplicity=max(multiplicities),
                     auto_equals_fixed_geometry=bool(auto),
                     equivalent_fixed_geometries=json.dumps([['zs','zu','ru'][g] for g in auto])))
df=pd.DataFrame(rows)
df.to_csv(T/'duplicate_audit.csv',index=False)
stats=dict(n=len(df),tasks_with_duplicates=int((df.removed>0).sum()),
           tasks_with_triplicated_original_view=int((df.original_views_with_triplication>0).sum()),
           tasks_with_auto_equal_to_fixed_geometry=int(df.auto_equals_fixed_geometry.sum()),
           pseudo_views=int(df.pseudo_views.sum()),unique_pseudo_views=int(df.unique.sum()))
(T/'duplicate_summary.json').write_text(json.dumps(stats,indent=2)+'\n')
source=pd.read_csv(T/'source_overlap_diagnostics.csv')
summary=[]
for mode in ['other_view','dedup','ridge']:
    default=source[source['mode']=='base'].set_index('dataset')
    control=source[source['mode']==mode].set_index('dataset')
    names=default.index.intersection(control.index)
    for metric in ['mean_teacher_ACC','mean_NMI','mean_matched_agreement','hidden_J']:
        a=default.loc[names,metric].to_numpy();b=control.loc[names,metric].to_numpy()
        if not len(a):continue
        rng=np.random.default_rng(20261129);d=b-a;boot=rng.choice(d,(10000,len(d))).mean(1)
        summary.append(dict(mode=mode,quantity=metric,n=len(names),default=a.mean(),control=b.mean(),
                            delta=d.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
pd.DataFrame(summary).to_csv(T/'source_overlap_summary.csv',index=False)
print('Exact overlap:',stats)
