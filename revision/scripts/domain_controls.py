"""Matched domain diagnostics for the reviewer's image-domain question.

This is a descriptive analysis of the registered fits, not model selection.
Each comparison is formed within a task before averaging over a domain.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';T=R/'tables'
sys.path.insert(0,str(ROOT/'DUET_supplement/DUET_TPAMI_paper/scripts'))
os.environ['DUET_RAW']=str(ROOT/'DUET_results/raw')
import duetdata as dd

def interval(values):
    values=np.asarray(values,float)
    draws=np.random.default_rng(20261129).choice(values,(10000,len(values))).mean(1)
    return dict(delta=values.mean(),ci_low=np.quantile(draws,.025),ci_high=np.quantile(draws,.975))

pipeline=pd.read_csv(T/'same_pipeline_all_metrics_per_dataset.csv')
pipeline['domain']=pipeline.dataset.map(dd.DOM_OF)
rows=[]
for (method,domain,metric),q in pipeline.groupby(['method','domain','metric']):
    rows.append(dict(method=method,domain=domain,metric=metric,n=len(q),
                     domain_target=len(dd.DOMAIN[domain]),DUET=q.DUET.mean(),
                     competitor=q.competitor.mean(),**interval(q.delta)))
pd.DataFrame(rows).to_csv(T/'same_pipeline_by_domain.csv',index=False)

matched=pd.read_csv(T/'fastmice_backend_matched.csv')
matched['domain']=matched.dataset.map(dd.DOM_OF)
rows=[]
for domain,q in matched.groupby('domain'):
    rows.append(dict(domain=domain,n=len(q),domain_target=len(dd.DOMAIN[domain]),
                     DUET=q.DUET_ACC.mean(),native=q.native_ACC.mean(),
                     shared_pipeline=q.four_geometry_ACC.mean(),
                     DUET_minus_shared=(q.DUET_ACC-q.four_geometry_ACC).mean(),
                     **interval(q.pipeline_gain)))
pd.DataFrame(rows).to_csv(T/'fastmice_by_domain.csv',index=False)

mechanisms=pd.read_csv(T/'mechanisms_all_metrics_per_dataset.csv')
mechanisms['domain']=mechanisms.dataset.map(dd.DOM_OF)
rows=[]
for (domain,variant,metric),q in mechanisms.groupby(['domain','variant','metric']):
    rows.append(dict(domain=domain,variant=variant,metric=metric,n=len(q),
                     domain_target=len(dd.DOMAIN[domain]),DUET=q.DUET.mean(),
                     control=q.control.mean(),**interval(q.delta)))
pd.DataFrame(rows).to_csv(T/'mechanisms_by_domain.csv',index=False)
(R/'docs/domain_analysis.json').write_text(json.dumps(dict(
    analysis='descriptive follow-up requested by the image-domain review comment',
    new_fitting=False,selection_or_tuning=False,bootstrap_unit='dataset within domain',
    bootstrap_seed=20261129,bootstrap_resamples=10000,
    intervals='pointwise descriptive intervals; no new multiplicity-adjusted significance claims',
    domain_assignment='unchanged six-domain benchmark assignment',
    native_pipeline_comparison='same OpenBLAS library and same GPU consensus readout; native ten fits versus four geometries with ten fits each',
    causal_interpretation='Domain means do not identify view heterogeneity as a causal mechanism.'
),indent=2)+'\n')
print('Matched domain controls:',len(pipeline),'metric rows;',len(matched),'FastMICE pairs')
