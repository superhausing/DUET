"""Matched subsets, dependence sensitivity, new budget controls and hardware records."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,sys,collections
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';T=R/'tables'
def rd(p):return json.loads(p.read_text())
def save(name,rows):
 if rows:pd.DataFrame(rows).to_csv(T/(name+'.csv'),index=False)
def paired(v):
 v=np.array(v);rng=np.random.default_rng(20261129);b=rng.choice(v,(10000,len(v))).mean(1)
 return dict(n=len(v),delta=v.mean(),ci_low=np.quantile(b,.025),ci_high=np.quantile(b,.975),p=wilcoxon(v).pvalue if np.any(v) else 1.,wins=sum(v>.05),ties=sum(abs(v)<=.05),losses=sum(v<-.05))
def base(n):
 p=R/'raw/mechanisms'/f'{n}_s10_o0.json';return rd(p)['metrics']['base']['mean'][0] if p.exists() else rd(ROOT/'DUET_results/raw/main'/(n+'.json'))['mean'][0]
rows=[]
for p in (R/'raw/cvsp_matched_budgets').glob('*/summary.json'):
 r=rd(p);old=rd(R/'raw/pipeline/cvsp'/r['dataset']/'summary.json');rows.append(dict(dataset=r['dataset'],DUET_ACC=base(r['dataset']),CVSP_default_budget_ACC=old['uniform_consensus'][0],CVSP_three_budgets_ACC=r['consensus'][0],DUET_minus_three_budgets=base(r['dataset'])-r['consensus'][0]))
save('cvsp_matched_budgets',rows)
if rows:save('cvsp_matched_budgets_summary',[dict(DUET_ACC=np.mean([r['DUET_ACC'] for r in rows]),CVSP_ACC=np.mean([r['CVSP_three_budgets_ACC'] for r in rows]),**paired([r['DUET_minus_three_budgets'] for r in rows]))])
budget_rows=[]
for p in (R/'raw/cvsp_matched_budgets').glob('*/summary.json'):
 r=rd(p);name=r['dataset'];old=rd(R/'raw/pipeline/cvsp'/name/'summary.json')
 fitted=R/'raw/mechanisms'/f'{name}_s10_o0.json'
 duet=rd(fitted)['metrics']['base']['mean'] if fitted.exists() else rd(ROOT/'DUET_results/raw/main'/(name+'.json'))['mean']
 for i,metric in enumerate(['ACC','NMI','ARI']):
  budget_rows.append(dict(dataset=name,metric=metric,DUET=duet[i],
                         CVSP_single_budget=old['uniform_consensus'][i],
                         CVSP_three_budgets=r['consensus'][i],
                         budget_gain=r['consensus'][i]-old['uniform_consensus'][i],
                         model_difference=duet[i]-r['consensus'][i]))
save('cvsp_budget_decomposition_tasks',budget_rows)
budget_summary=[]
if budget_rows:
 for metric,q in pd.DataFrame(budget_rows).groupby('metric'):
  for contrast in ['budget_gain','model_difference']:
   budget_summary.append(dict(metric=metric,contrast=contrast,DUET=q.DUET.mean(),
                              CVSP_single_budget=q.CVSP_single_budget.mean(),
                              CVSP_three_budgets=q.CVSP_three_budgets.mean(),
                              **paired(q[contrast].to_numpy())))
 budget_summary=pd.DataFrame(budget_summary)
 for metric in ['ACC','NMI','ARI']:
  ordered=budget_summary[budget_summary.metric==metric].sort_values('p')
  budget_summary.loc[ordered.index,'p_holm']=np.minimum(1,np.maximum.accumulate(ordered.p.to_numpy()*[2,1]))
 save('cvsp_budget_decomposition_summary',budget_summary.to_dict('records'))
native=[]
for p in (R/'raw/fastmice_native_openblas').glob('*/summary.json'):
 r=rd(p);q=R/'raw/pipeline/fastmice'/r['dataset']/'summary.json'
 if not q.exists() or r.get('readout_backend')!='same pipeline GPU coassoc, seed 4242':continue
 z=rd(q);native.append(dict(dataset=r['dataset'],native_ACC=r['consensus'][0],four_geometry_ACC=z['uniform_consensus'][0],pipeline_gain=z['uniform_consensus'][0]-r['consensus'][0],DUET_ACC=base(r['dataset']),backend=r['backend']))
save('fastmice_backend_matched',native)
if native:save('fastmice_backend_matched_summary',[dict(native_ACC=np.mean([r['native_ACC'] for r in native]),four_geometry_ACC=np.mean([r['four_geometry_ACC'] for r in native]),**paired([r['pipeline_gain'] for r in native]))])
# Dependence sensitivity of same-pipeline comparisons, including the saturated-task omission.
families={'Caltech101-7':'Caltech101','Caltech101-20':'Caltech101','Yale':'Yale','YaleB':'Yale','3Sources':'UCD-news','BBC':'UCD-news','BBCSport':'UCD-news','Handwritten':'UCI-digits','MFeat':'UCI-digits'}
sys.path.insert(0,str(ROOT/'DUET_supplement/DUET_TPAMI_paper/scripts'));os.environ['DUET_RAW']=str(ROOT/'DUET_results/raw');import duetdata as dd
q=pd.read_csv(T/'fair_pipeline_paired.csv');rob=[]
for method,df in q.groupby('method'):
 for unit in ['dataset','family','domain','without_CIFAR10']:
  vals=collections.defaultdict(list)
  for row in df.itertuples():
   name=row.dataset
   if unit=='without_CIFAR10' and name=='CIFAR10':continue
   fam='UCD-Twitter' if name.startswith('Twitter-') else families.get(name,name)
   key=fam if unit=='family' else dd.DOM_OF[name] if unit=='domain' else name
   vals[key].append(row.DUET_minus_pipeline)
  if vals:rob.append(dict(method=method,unit=unit,**paired([np.mean(v) for v in vals.values()])))
save('same_pipeline_grouped_robustness',rob)
# A modern noise baseline is compared only on an identical completed task/condition set.
noise=pd.read_csv(T/'noise_matched_consensus.csv');modern=[]
for name in ['BDGP','MSRCv1','BBCSport']:
 if sum((noise.dataset==name)&(noise.method=='MVCAN'))!=3:continue
 for count in [0,1,2]:
  sel=noise[(noise.dataset==name)&(noise.noise_views==count)]
  for method in ['DUET','coem','MVCAN']:
   a=sel[sel.method==method]
   if len(a):modern.append(dict(dataset=name,noise_views=count,method=method,ACC=a.iloc[0].ACC,NMI=a.iloc[0].NMI,ARI=a.iloc[0].ARI))
save('modern_noise_matched_tasks',modern)
if modern:
 df=pd.DataFrame(modern);ss=df.groupby(['method','noise_views']).agg(n=('dataset','size'),ACC=('ACC','mean'),NMI=('NMI','mean'),ARI=('ARI','mean')).reset_index();ss.to_csv(T/'modern_noise_matched_summary.csv',index=False)
# Statistical family for the four primary same-input methods.
p=T/'fair_pipeline_summary.csv'
if p.exists():
 d=pd.read_csv(p);d['p_holm']=dd.holm(d.p.to_numpy());d.to_csv(p,index=False)
# Runtime/library identity is independent of metric selection.
e=rd(R/'docs/environment.json');e['octave_blas_after_intervention']=os.path.realpath('/usr/lib/x86_64-linux-gnu/libblas.so.3');e['octave_blas_before_intervention']='/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.10.0';(R/'docs/environment.json').write_text(json.dumps(e,indent=1))
sources=rd(R/'docs/external_sources.json')
if not any(s['name']=='FastMICE' for s in sources):sources.append(dict(name='FastMICE',commit='7feccc0cd035812e16da78265464838b3c2db282',remote='https://github.com/huangdonghere/FastMICE.git'))
(R/'docs/external_sources.json').write_text(json.dumps(sources,indent=1));print('additional summaries',len(rows),'budget controls',len(native),'backend-matched pairs',len(modern),'modern-noise records')
# Complete metric profiles for the same-input comparisons.
profiles=[];details=[]
for p in (R/'raw/pipeline').glob('*/*/summary.json'):
 z=rd(p);name=z['dataset'];default=rd(R/'raw/mechanisms'/f'{name}_s10_o0.json')['metrics']['base']['mean'] if (R/'raw/mechanisms'/f'{name}_s10_o0.json').exists() else rd(ROOT/'DUET_results/raw/main'/(name+'.json'))['mean']
 for i,metric in enumerate(['ACC','NMI','ARI']):details.append(dict(dataset=name,method=z['method'],metric=metric,DUET=default[i],competitor=z['uniform_consensus'][i],delta=default[i]-z['uniform_consensus'][i]))
save('same_pipeline_all_metrics_per_dataset',details)
df=pd.DataFrame(details)
for (method,metric),q in df.groupby(['method','metric']):profiles.append(dict(method=method,metric=metric,DUET=q.DUET.mean(),competitor=q.competitor.mean(),**paired(q.delta)))
df=pd.DataFrame(profiles)
for metric in ['ACC','NMI','ARI']:
 mask=df.metric==metric;df.loc[mask,'p_holm_within_metric']=dd.holm(df.loc[mask,'p'].to_numpy())
df.to_csv(T/'same_pipeline_all_metrics.csv',index=False)
# Paired mechanism profiles use the refitted default in the identical file.
mechanism_details=[]
reproduction=[]
for p in (R/'raw/mechanisms').glob('*_s10_o0.json'):
 z=rd(p)
 archived=rd(ROOT/'DUET_results/raw/main'/(z['dataset']+'.json'))['mean']
 for j,metric in enumerate(['ACC','NMI','ARI']):
  current=z['metrics']['base']['mean'][j]
  reproduction.append(dict(dataset=z['dataset'],metric=metric,historical=archived[j],refitted=current,delta=current-archived[j]))
 for variant, result in z['metrics'].items():
  if variant=='base':continue
  for j,metric in enumerate(['ACC','NMI','ARI']):
   reference=z['metrics']['base']['mean'][j];value=result['mean'][j]
   mechanism_details.append(dict(dataset=z['dataset'],variant=variant,metric=metric,
                                 DUET=reference,control=value,delta=value-reference))
if mechanism_details:
 save('mechanisms_all_metrics_per_dataset',mechanism_details)
 profiles=[]
 for (variant,metric),q in pd.DataFrame(mechanism_details).groupby(['variant','metric']):
  profiles.append(dict(variant=variant,metric=metric,DUET=q.DUET.mean(),control=q.control.mean(),**paired(q.delta)))
 df=pd.DataFrame(profiles)
 for metric in ['ACC','NMI','ARI']:
  mask=df.metric==metric;df.loc[mask,'p_holm']=dd.holm(df.loc[mask,'p'].to_numpy())
 df.to_csv(T/'mechanisms_all_metrics.csv',index=False)
if reproduction:
 save('default_refit_per_dataset',reproduction)
 summaries=[]
 for metric,q in pd.DataFrame(reproduction).groupby('metric'):
  largest=q.loc[q.delta.abs().idxmax()]
  summaries.append(dict(metric=metric,n=len(q),historical=q.historical.mean(),refitted=q.refitted.mean(),
                        mean_delta=q.delta.mean(),maximum_absolute_delta=abs(largest.delta),maximum_difference_task=largest.dataset))
 save('default_refit_summary',summaries)
# Parameter-free references with their actual input/cluster-number conventions.
added=[];comic=[]
for folder in ['amgl','comic','simplemkkm']:
 for p in (R/'raw'/folder).glob('*.json'):
  z=rd(p)
  if z.get('status')!='complete':continue
  name=z['dataset'];met=z.get('consensus',z.get('metrics'));default=rd(ROOT/'DUET_results/raw/main'/(name+'.json'))['mean']
  added.append(dict(dataset=name,method=folder,ACC=met[0],NMI=met[1],ARI=met[2],DUET_ACC=default[0],DUET_NMI=default[1],DUET_ARI=default[2]))
  if folder=='comic':comic.append(dict(dataset=name,k=z['true_k'],inferred_k=z['inferred_clusters'],ACC=met[0],NMI=met[1],ARI=met[2]))
save('parameter_free_metrics',added);save('comic_inferred_clusters',comic)
df=pd.DataFrame(added);agg=[]
for method,q in df.groupby('method'):
 for metric in ['ACC','NMI','ARI']:agg.append(dict(method=method,metric=metric,DUET=q['DUET_'+metric].mean(),competitor=q[metric].mean(),**paired(q['DUET_'+metric]-q[metric])))
df=pd.DataFrame(agg)
for metric in ['ACC','NMI','ARI']:
 mask=df.metric==metric;df.loc[mask,'p_holm_within_metric']=dd.holm(df.loc[mask,'p'].to_numpy())
df.to_csv(T/'parameter_free_summary.csv',index=False)
# Same generation seeds at all strengths: no pseudo-replication over readouts.
q=pd.read_csv(T/'shared_nuisance_per_generation.csv');q.groupby(['strength','variant']).agg(generations=('generation','nunique'),ACC=('ACC','mean'),nuisance_ACC=('nuisance_ACC','mean'),mean_NMI=('mean_NMI','mean'),hidden_J=('hidden_J','mean')).reset_index().to_csv(T/'shared_nuisance_summary.csv',index=False)
# Efficiency outputs retain contention labels and do not imply isolated speedups.
ann=[]
for p in (R/'raw/ann').glob('*.json'):
 z=rd(p);ann.append(dict(dataset=z['dataset'],backend=z['backend'],ACC=z['mean'][0],NMI=z['mean'][1],ARI=z['mean'][2],seconds=z['seconds'],minimum_neighbor_recall=min((a['recall'] for a in z['search']),default=np.nan),search_seconds=sum(a['seconds'] for a in z['search']) if z['search'] else np.nan))
save('ann_efficiency',ann)
compression=[]
for p in (R/'raw/compression').glob('*.json'):
 z=rd(p)
 for key in ['baseline','projected_US','unit_U']:
  compression.append(dict(dataset=z['dataset'],representation=key,dimensions=z['original_dimensions'] if key=='baseline' else z['compressed_dimensions'],ACC=z[key]['mean'][0],NMI=z[key]['mean'][1],ARI=z[key]['mean'][2],energy=z['retained_Frobenius_energy'],bytes=z['embedding_bytes'] if key=='baseline' else z['compressed_bytes']))
save('compression',compression)
stability=[];stability_summary=[]
for p in (R/'raw/compression_stability').glob('*/summary.json'):
 z=rd(p)
 for variant in ['projected_US','unit_U']:
  for j,metric in enumerate(['ACC','NMI','ARI']):
   values=np.array([c[variant]['mean'][j] for c in z['cells']])
   for c in z['cells']:
    stability.append(dict(dataset=z['dataset'],projection_seed=c['seed'],variant=variant,metric=metric,
        mean=c[variant]['mean'][j],readout_std=c[variant]['std'][j],energy=c['retained_Frobenius_energy']))
   stability_summary.append(dict(dataset=z['dataset'],variant=variant,metric=metric,projection_seeds=len(values),
       baseline=z['baseline']['mean'][j],mean=values.mean(),projection_std=values.std(ddof=1),
       minimum=values.min(),maximum=values.max(),delta=values.mean()-z['baseline']['mean'][j]))
save('compression_stability',stability);save('compression_stability_summary',stability_summary)
cpu=[]
for p in (R/'raw/cpu_reference').glob('*.json'):
 z=rd(p);cpu.append(dict(dataset=z['dataset'],threads=z['threads'],fit_seconds=z['fit_including_preprocessing_seconds'],readout_seconds=z['readout_seconds'],total_seconds=z['total_seconds'],ACC=z['metrics']['mean'][0],peak_RSS_MiB=z['peak_process_rss_KiB']/1024))
save('cpu_reference',cpu)

# The geometry claim is evaluated in the competing models themselves. Exclude
# adaptive auto from this three-geometry comparison because it can duplicate one
# of the fixed geometries; every point uses the existing ten-seed consensus.
geo=pd.read_csv(T/'competitor_geometry_per_dataset.csv')
geometry_rows=[];geometry_tasks=[]
for method,q in geo.groupby('method'):
 q=q[q.geometry.isin(['zs','zu','ru'])]
 pivot=q.pivot(index='dataset',columns='geometry',values='ACC').dropna()
 if len(pivot)==0:continue
 gaps=pivot.max(axis=1)-pivot.min(axis=1)
 for name in pivot.index:
  row=pivot.loc[name];geometry_tasks.append(dict(method=method,dataset=name,gap=gaps.loc[name],
      zs=row.zs,zu=row.zu,ru=row.ru,best=row.idxmax()))
 geometry_rows.append(dict(method=method,n=len(pivot),zs=pivot.zs.mean(),zu=pivot.zu.mean(),
      ru=pivot.ru.mean(),mean_gap=gaps.mean(),median_gap=gaps.median(),gap_over_five=int((gaps>5).sum()),
      best_zs=int((pivot.idxmax(axis=1)=='zs').sum()),best_zu=int((pivot.idxmax(axis=1)=='zu').sum()),
      best_ru=int((pivot.idxmax(axis=1)=='ru').sum())))
save('competitor_three_geometry_summary',geometry_rows)
save('competitor_three_geometry_tasks',geometry_tasks)

# Cluster-number/readout control on the unchanged fitted COMIC representation.
known=[]
for p in (R/'raw/comic_known_k').glob('*.json'):
 z=rd(p)
 if z.get('status')!='complete':continue
 d=rd(ROOT/'DUET_results/raw/main'/(z['dataset']+'.json'))['mean']
 for j,metric in enumerate(['ACC','NMI','ARI']):
  known.append(dict(dataset=z['dataset'],metric=metric,k=z['k'],native_clusters=z['native_clusters'],
                    native=z['native_metrics'][j],known_k=z['known_k_metrics']['mean'][j],
                    DUET=d[j],delta=d[j]-z['known_k_metrics']['mean'][j],
                    native_repeat_agreement=z['native_repeat_matched_agreement']))
save('comic_known_k',known)
if known:
 df=pd.DataFrame(known);summary=[]
 for metric,q in df.groupby('metric'):
  summary.append(dict(metric=metric,DUET=q.DUET.mean(),native=q.native.mean(),known_k=q.known_k.mean(),
                      known_k_gain_over_native=(q.known_k-q.native).mean(),**paired(q.delta)))
 save('comic_known_k_summary',summary)
