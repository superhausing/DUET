import os
for _thread_key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[_thread_key]='2'
"""Summarize completed fits, preserve paired datasets and expose coverage explicitly."""
from pathlib import Path
import sys,json,runpy,collections,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';RAW=R/'raw'
scope=runpy.run_path(str(Path(__file__).with_name('analyze_revision.py')))
save=scope['savecsv'];paired=scope['paired'];table=scope['markdown'];dd=scope['dd'];lines=[]
def read(p):return json.loads(p.read_text())
def files(pattern):return [read(p) for p in RAW.glob(pattern)]
def mainacc(n):
 p=RAW/'mechanisms'/f'{n}_s10_o0.json'
 return read(p)['metrics']['base']['mean'][0] if p.exists() else dd.MAIN[n]['mean'][0]
# Fair-input controls: all comparisons are on each method's completed intersection.
pipe=files('pipeline/*/*/summary.json');ps=[];per=[];geo=[]
for r in pipe:
 n=r['dataset'];m=r['method'];acc=r['uniform_consensus'][0];base=dd.base(m,n,'free',0)
 per.append(dict(dataset=n,method=m,pipeline_ACC=acc,DUET_ACC=mainacc(n),DUET_minus_pipeline=mainacc(n)-acc,historical_baseline_ACC=base,pipeline_minus_historical=acc-base))
 for g in r['geometries']:geo.append(dict(dataset=n,method=m,geometry=g['geometry'],ACC=g['consensus'][0],NMI=g['consensus'][1],ARI=g['consensus'][2]))
for m in sorted({r['method'] for r in per}):
 rr=[r for r in per if r['method']==m];ps.append(dict(method=m,pipeline_ACC=float(np.mean([r['pipeline_ACC'] for r in rr])),DUET_ACC=float(np.mean([r['DUET_ACC'] for r in rr])),pipeline_gain_over_historical=float(np.nanmean([r['pipeline_minus_historical'] for r in rr])),**paired([r['DUET_minus_pipeline'] for r in rr])))
save('fair_pipeline_paired',per);save('fair_pipeline_summary',ps);save('competitor_geometry_per_dataset',geo)
gaps=[]
for r in pipe:
 values=[g['consensus'][0] for g in r['geometries']];gaps.append(dict(dataset=r['dataset'],method=r['method'],max_minus_min=max(values)-min(values),best=r['geometries'][int(np.argmax(values))]['geometry'],worst=r['geometries'][int(np.argmin(values))]['geometry']))
save('competitor_geometry_gap',gaps)
lines+=['## 公平输入下的性能与几何收益','',table(ps,['method','n','DUET_ACC','pipeline_ACC','delta','ci_low','ci_high','p']),'','delta = DUET − 同预处理基线；每行只使用该基线已完成的数据集。几何、平滑和模型共同构成完整系统，额外对照用于定量拆分这些贡献。完整 46 集结论只在覆盖齐全后生成。','']
# Graph-filter methods.
graph=[]
for method,folder in [('MvAGC','graph_filter'),('SMC','smc')]:
 for p in (RAW/folder).glob('*.json'):
  r=read(p)
  if 'dataset' not in r:continue
  graph.append(dict(dataset=r['dataset'],method=method,ACC=r['consensus'][0],NMI=r['consensus'][1],ARI=r['consensus'][2],DUET_ACC=mainacc(r['dataset']),seeds=len(r['seeds']),seconds=r.get('seconds',r.get('time')),settings='fixed official demo transfer'))
save('graph_filter',graph)
gsumm=[]
for m in ['MvAGC','SMC']:
 rs=[r for r in graph if r['method']==m]
 if rs:gsumm.append(dict(method=m,ACC=float(np.mean([r['ACC'] for r in rs])),DUET_ACC=float(np.mean([r['DUET_ACC'] for r in rs])),**paired([r['DUET_ACC']-r['ACC'] for r in rs])))
save('graph_filter_summary',gsumm);lines+=['## 图滤波多视图对照','',table(gsumm,['method','n','DUET_ACC','ACC','delta','ci_low','ci_high']),'','MvAGC 与 SMC 保留官方示例的固定参数；核心数值步骤分别进行了官方函数对拍和独立约束优化核对。','']
# External frozen transfer.
transfer=[]
for p in (RAW/'heldout/mechanisms').glob('*_s10_o0.json'):
 r=read(p);transfer.append(dict(dataset=r['dataset'],method='DUET',ACC=r['metrics']['base']['mean'][0],NMI=r['metrics']['base']['mean'][1],ARI=r['metrics']['base']['mean'][2],strict_unexposed=r['dataset']!='FashionMNIST-test'))
for r in files('heldout/pipeline/*/*/summary.json'):
 transfer.append(dict(dataset=r['dataset'],method=r['method']+' + same pipeline',ACC=r['uniform_consensus'][0],NMI=r['uniform_consensus'][1],ARI=r['uniform_consensus'][2],strict_unexposed=r['dataset']!='FashionMNIST-test'))
save('external_transfer',transfer);lines+=['## 冻结配置后的外部迁移','',table(transfer,['dataset','method','ACC','NMI','ARI','strict_unexposed']),'','采用事先固定的视图构造。Fashion-MNIST 的历史来源曾用于校准，列为表示迁移；其余任务在已检查的开发记录中未见使用。新闻、医学特征拆分等属于构造的多视图任务。','']
# Full pipeline global anchor blocks.
seeds=[]
for name in ['BBCSport','Cora','Wikipedia','Dermatology','CCV','MSRCv1']:
 rr=[]
 for offset in [0,100,200]:
  p=RAW/'mechanisms'/f'{name}_s10_o{offset}.json'
  if p.exists():rr.append(read(p))
 if len(rr)==3:
  M=np.array([r['metrics']['base']['mean'] for r in rr]);S=np.array([r['metrics']['base']['std'] for r in rr]);seeds.append(dict(dataset=name,blocks=3,ACC=M[:,0].mean(),anchor_block_std_ACC=M[:,0].std(ddof=1),mean_readout_std_ACC=S[:,0].mean(),worst_block_ACC=M[:,0].min(),best_block_ACC=M[:,0].max(),block_ACCs=json.dumps(M[:,0].tolist())))
save('global_seed_variation',seeds);lines+=['## 完整流程随机性','',table(seeds,['dataset','blocks','ACC','anchor_block_std_ACC','mean_readout_std_ACC','worst_block_ACC']),'','整组锚点种子分别为 0–9、100–109、200–209；每组都保留三个预算及五次最终读出。三组样本量较小，不作为精确尾部风险估计。','']
# Noise comparison with matched seed consensus.
noise=[]
for r in files('noise_controls/*.json'):
 noise.append(dict(dataset=r['dataset'],noise_views=r['noise_views'],method=r['method'],ACC=r['metrics']['mean'][0],NMI=r['metrics']['mean'][1],ARI=r['metrics']['mean'][2],source='new fit'))
for n in ['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia']:
 for c in [0,1,2]:
  p=ROOT/'DUET_results/raw'/('main' if c==0 else f'noise/noise_{c}')/(n+'.json')
  if p.exists():z=read(p);noise.append(dict(dataset=n,noise_views=c,method='DUET',ACC=z['mean'][0],NMI=z['mean'][1],ARI=z['mean'][2],source='reused matching historical fit'))
for r in files('mvcan_noise/*/summary.json'):noise.append(dict(dataset=r['dataset'],noise_views=r['noise_views'],method='MVCAN',ACC=r['consensus'][0],NMI=r['consensus'][1],ARI=r['consensus'][2],source='new official-code fit'))
save('noise_matched_consensus',noise)
ns=[]
for m in ['DUET','coem']:
 for c in [0,1,2]:
  rs=[r for r in noise if r['method']==m and r['noise_views']==c and r['dataset']!='BDGP']
  if len(rs)==6:ns.append(dict(method=m,noise_views=c,n=6,ACC=float(np.mean([r['ACC'] for r in rs]))))
save('noise_six_dataset_summary',ns);lines+=['## 同一共识口径下的抗噪声能力','',table(ns,['method','noise_views','n','ACC']),'','coEM 每一档使用相同的十个种子并做共识；DUET 复用相同噪声构造与种子的历史完整运行。MVCAN 的 BDGP 三档结果在完成后另表给出。','']
# Sensitivity: reuse matching cells, no partial means disguised as 46-task means.
tags=['lam_0.1','lam_10','snn_5','snn_20','budgets_1','budgets_1-2-5-10','tau_0.03','tau_0.3','tau_1.0'];sens=[]
for tag in tags:
 for n in dd.NAMES:
  p=ROOT/'DUET_results/raw/sensitivity'/tag/(n+'.json');source='historical'
  if not p.exists():p=RAW/'sensitivity'/tag/(n+'.json');source='new'
  if p.exists():r=read(p);sens.append(dict(dataset=n,variant=tag,ACC=r['mean'][0],NMI=r['mean'][1],ARI=r['mean'][2],delta_ACC=r['mean'][0]-dd.MAIN[n]['mean'][0],source=source))
save('sensitivity_all_cells',sens);ss=[]
for tag in tags:
 rr=[r for r in sens if r['variant']==tag]
 if rr:ss.append(dict(variant=tag,n=len(rr),ACC=float(np.mean([r['ACC'] for r in rr])),delta_ACC=float(np.mean([r['delta_ACC'] for r in rr]))))
save('sensitivity_coverage',ss)
# Additional named parameter-free baselines.
added=[]
for folder in ['amgl','comic','simplemkkm']:
 for n in dd.NAMES:
  p=RAW/folder/(n+'.json')
  if not p.exists():continue
  r=read(p);added.append(dict(dataset=n,method=folder,status=r['status'],ACC=(r.get('consensus',r.get('metrics',[None]))[0]),seconds=r['seconds'],inferred_clusters=r.get('inferred_clusters',''),error=r.get('error','')))
save('parameter_free_baselines',added)
# CVSP matched aggregation, full grids and oracle-winner refits distinguished.
cv=[]
for r in files('cvsp_protocol/*/summary.json'):
 cv.append(dict(dataset=r['dataset'],grid_cells=r['config_count'],full_grid=r['full_grid'],default_single=r['default']['single_seed0'][0],default_consensus=r['default']['consensus'][0],oracle_single=r['historical_oracle'][0],single_winner_ten_seed=r['single_winner_refit']['consensus'][0],oracle_after_consensus=r['oracle_after_consensus']['consensus'][0] if r['oracle_after_consensus'] else '',DUET_ACC=mainacc(r['dataset'])))
save('cvsp_protocol',cv)
# ACM pairwise partitions and majority rates.
sys.path.insert(0,str(ROOT/'DUET'));from duet import ops
acm=[];parts={}
for p in (RAW/'protocol').glob('*__ACM.json'):
 r=read(p);z=np.load(p.with_suffix('.npz'));key=f"consensus_{r.get('default_index',-1)}"
 if key in z:parts[r['method']]=z[key]
for i,a in enumerate(sorted(parts)):
 for b in sorted(parts)[i+1:]:acm.append(dict(method_a=a,method_b=b,NMI=ops.nmi(parts[a],parts[b]),matched_agreement=ops.acc(parts[a],parts[b])))
save('ACM_pairwise_partitions',acm)
maj=[]
for n in dd.NAMES:
 z=np.load((ROOT/'data/npz' if (ROOT/'data/npz').exists() else ROOT.parent/'data/npz')/(n+'.npz'));y=z['y'];maj.append(dict(dataset=n,n=len(y),k=int(y.max()+1),majority_percent=100*np.bincount(y).max()/len(y)))
save('majority_rate_all_datasets',maj)
# Dataset-level theoretical quantities of new source-exclusion controls.
sharing=[]
for p in (RAW/'mechanisms').glob('*_s10_o0.json'):
 r=read(p)
 for mode in r['modes']:
  c=[q for q in r['cert'] if q['mode']==mode];sharing.append(dict(dataset=r['dataset'],mode=mode,mean_teacher_ACC=100*np.mean([q['R'] for q in c]),mean_NMI=np.mean([q['NMI'] for q in c]),mean_matched_agreement=np.mean([q['A'] for q in c]),hidden_J=np.mean([(1+q['A'])/2-q['R'] for q in c])))
save('source_overlap_diagnostics',sharing)
# Summary must not call queued fits complete.
coverage=dict(mechanism_datasets=len(list((RAW/'mechanisms').glob('*_s10_o0.json'))),mechanism_target=46,pipeline={m:sum(r['method']==m for r in pipe) for m in ['coem','cvsp','fastmice','scmvc']},pipeline_target_per_method=46,graph_filter={m:sum(r['method']==m for r in graph) for m in ['MvAGC','SMC']},graph_target_per_method=8,global_seed_datasets=len(seeds),global_seed_target=6,sensitivity_cells=len(sens),sensitivity_target=414,cvsp_oracle_refit_datasets=len(cv),cvsp_refit_target=46,mvcan_noise_conditions=len(files('mvcan_noise/*/summary.json')),mvcan_target=9,shared_nuisance_conditions=len(list((RAW/'shared_nuisance').glob('*_s10_o0.json'))),shared_nuisance_target=15,ann_conditions=len(list((RAW/'ann').glob('*.json'))),ann_target=4,compression_datasets=len(list((RAW/'compression').glob('*.json'))),compression_target=3)
coverage.update(noise_weighting_conditions=len(list((RAW/'noise_weighting').glob('*_s10_o0.json'))),noise_weighting_target=12,cvsp_matched_budget_datasets=len(files('cvsp_matched_budgets/*/summary.json')),cvsp_matched_budget_target=46,fastmice_native_datasets=len(files('fastmice_native_openblas/*/summary.json')),fastmice_native_target=46,cpu_reference_datasets=len(list((RAW/'cpu_reference').glob('*.json'))),cpu_reference_target=3)
coverage.update(simplemkkm_datasets=sum(1 for p in (RAW/'simplemkkm').glob('*.json') if read(p).get('status')=='complete'),simplemkkm_target=8)
coverage.update(paired_seed_conditions=len(files('paired_seed_blocks/block_*/*/*/summary.json')),paired_seed_target=24)
coverage.update(comic_known_k_datasets=sum(1 for p in (RAW/'comic_known_k').glob('*.json') if read(p).get('status')=='complete'),comic_known_k_target=8)
coverage.update(compression_stability_datasets=len(files('compression_stability/*/summary.json')),compression_stability_target=3)
coverage.update(noise_same_pipeline_conditions=len(files('noise_pipeline/*/*/summary.json')),noise_same_pipeline_target=24)
(R/'STATUS.json').write_text(json.dumps(coverage,indent=2))
(R/'REPORT_新增实验.md').write_text((R/'REPORT_新增实验.md').read_text()+'\n'+'\n'.join(lines)+'\n')
(R/'REPORT.md').write_text((R/'REPORT_新增实验.md').read_text())
print(json.dumps(coverage,indent=1))
