import os
for _thread_key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[_thread_key]='2'
"""Generate reports exclusively from completed experiment files."""
from pathlib import Path
import json,csv,collections,sys
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[2];REV=ROOT/'revision';RAW=ROOT/'DUET_results/raw'
sys.path.insert(0,str(ROOT/'DUET_supplement/DUET_TPAMI_paper/scripts'))
import os
os.environ['DUET_RAW']=str(RAW)
import duetdata as dd
OUT=REV/'tables';OUT.mkdir(exist_ok=True)
def savecsv(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with open(OUT/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def markdown(rows,keys):
 return '\n'.join(['| '+' | '.join(keys)+' |','|'+'---|'*len(keys)]+['| '+' | '.join(f'{r.get(k,""):.3f}' if isinstance(r.get(k),float) else str(r.get(k,'')) for k in keys)+' |' for r in rows])
def paired(d):
 d=np.asarray(d);rng=np.random.default_rng(20261129);bs=rng.choice(d,(10000,len(d))).mean(1)
 return dict(n=len(d),delta=float(d.mean()),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),p=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.,wins=int((d>.05).sum()),ties=int((abs(d)<=.05).sum()),losses=int((d<-.05).sum()))
lines=['# 基础协议与历史结果审计','','本文件保存协议重算和历史记录的自动审计。主要新增结论与完整对照见 [实验报告](REPORT.md)，各实验完成范围见 `STATUS.json`。','']
# Symmetric global single configuration across the same labelled benchmark.
protocol=[json.loads(p.read_text()) for p in (REV/'raw/protocol').glob('*.json')]
from global_configuration_cells import comparable
summary=[];globalrows=[]
for method in sorted({r['method'] for r in protocol}):
 rs=[r for r in protocol if r['method']==method]
 usable,cells,common,availability=comparable(rs,'grid_single')
 if common:
  scores={key:np.mean([c[key]['metrics'][0] for c in cells]) for key in common}
  pick=max(sorted(common),key=lambda key:scores[key]);M=np.array([c[pick]['metrics'] for c in cells])
  globalrows.append(dict(method=method,n=len(M),config_identity=pick,ACC=float(M[:,0].mean()),NMI=float(M[:,1].mean()),ARI=float(M[:,2].mean()),same_datasets_DUET=float(np.mean([dd.MAIN[r['dataset']]['mean'][0] for r in usable])),selection='mean ACC on same development-exposed dataset intersection; single-run grid',common_config_count=len(common),availability=availability))
 complete=[r for r in rs if r['same_grid_covered'] and r.get('default_index',-1)>=0]
 for r in complete:
  defs=[c for c in r['grid_consensus'] if c['index']==r['default_index']]
  if not defs:continue
  d=defs[0];summary.append(dict(method=method,dataset=r['dataset'],default_seed0=d['single_seed0'][0],default_single_mean=d['single_mean'][0],default_consensus=d['metrics'][0],oracle_single=r['oracle_single']['metrics'][0],oracle_consensus=r['oracle_consensus_available_grid']['metrics'][0],single_winner_consensus=(r['single_winner_ten_seed']['metrics'][0] if r['single_winner_ten_seed'] else None)))
savecsv('global_configuration',globalrows);savecsv('factorial_protocol_per_dataset',summary)
lines+=['## 同一基准上选定一个全局配置（有监督开发对照）','',markdown(globalrows,['method','n','config_identity','ACC','same_datasets_DUET']), '',f'已审计 {len(protocol)} 个方法×数据集缓存；{sum(r["same_grid_covered"] for r in protocol)} 个具有完整匹配的单次／十种子网格。缺少非默认配置种子的缓存不进入完整交叉对照。','']
agg=[]
for m in sorted({r['method'] for r in summary}):
 rs=[r for r in summary if r['method']==m];agg.append(dict(method=m,n=len(rs),**{key:float(np.mean([r[key] for r in rs])) for key in ['default_seed0','default_single_mean','default_consensus','oracle_single','oracle_consensus']}))
savecsv('factorial_protocol',agg);lines+=['## 选参与共识的交叉对照（相同完整网格子集）','',markdown(agg,['method','n','default_seed0','default_consensus','oracle_single','oracle_consensus']),'']
# Theory diagnostics use observable matched agreement, include NMI proxy correction.
theory=[]
for name in dd.NAMES:
 c=np.array(dd.CERT[name]['cert']);groups={}
 for row in c:groups.setdefault(tuple(row[:2]),[]).append(row)
 rec=[]
 for group in groups.values():
  x=np.array(group);R=x[:,3:5].mean(1);A=x[:,5];a=x[:,6]
  # Archived ACC/agreement are fractions (assert rather than silently guessing).
  assert np.max(R)<=1.0001
  J=(1+A)/2-R;pi=np.exp((a-a.max())/.1);pi/=pi.sum();h=R.argmax()
  regret=R[h]-pi@R;hidden=pi@J-J[h];proxy=.5*((A[h]-a[h])-pi@(A-a));bound=.05*np.log(len(R))+hidden+proxy
  assert bound>=regret-1e-7, (name,regret,bound)
  rec.append([regret,bound,hidden,proxy,J.mean(),float(R[h]-bound>1/dd.DS[name]['k'])])
 t=np.mean(rec,0);theory.append(dict(dataset=name,regret=t[0]*100,bound=t[1]*100,hidden_term=t[2]*100,proxy_term=t[3]*100,J=t[4],teacher_lower_bound_above_chance_fraction=t[5],min_bound_slack=float(min(z[1]-z[0] for z in rec))))
savecsv('theory_bound_per_dataset',theory)
lines+=['## 理论适用范围','',f'默认温度项为 {100*.05*np.log(4):.3f} 个百分点。逐数据集实际 regret、隐藏项、NMI 代理项和界见 theory_bound_per_dataset.csv。该界针对加权平均教师 ACC；不是最终融合划分的 ACC 保证。','']
# Domain/source-sensitive statistics.
families={'Caltech101-7':'Caltech101','Caltech101-20':'Caltech101','Yale':'Yale','YaleB':'Yale','3Sources':'UCD-news','BBC':'UCD-news','BBCSport':'UCD-news','Handwritten':'UCI-digits','MFeat':'UCI-digits'}
for n in dd.NAMES:
 if n.startswith('Twitter-'):families[n]='UCD-Twitter'
rob=[]
for m in ['fastmice','coem']:
 vals={n:dd.MAIN[n]['mean'][0]-dd.base(m,n,'free',0) for n in dd.NAMES if np.isfinite(dd.base(m,n,'free',0))}
 for unit in ['dataset','family','domain']:
  g=collections.defaultdict(list)
  for n,v in vals.items():g[n if unit=='dataset' else families.get(n,n) if unit=='family' else dd.DOM_OF[n]].append(v)
  rob.append(dict(method=m,unit=unit,**paired([np.mean(x) for x in g.values()])))
savecsv('grouped_robustness',rob);lines+=['## 同源任务敏感性（历史比较）','',markdown(rob,['method','unit','n','delta','ci_low','ci_high','p']),'','家族分组是保守敏感性分析；没有样本标识时不能证明样本不重叠。','']
# ACM audit.
acm=[]
for r in protocol:
 if r['dataset']=='ACM':acm.append(dict(method=r['method'],majority_percent=100*r['majority_rate'],clusters=str(r.get('default_cluster_sizes')),seed_cluster_counts=str(r.get('default_seed_cluster_counts'))))
savecsv('ACM_cluster_audit',acm);lines+=['## ACM 与特征来源','',markdown(acm,['method','majority_percent','clusters']), '', 'CIFAR10 使用外部三视图深度特征；现有数据发布说明没有确认提取器及监督预训练范围。不能据此声称整个数据生成链条完全无标签。','']
# New mechanisms.
mech=[json.loads(p.read_text()) for p in (REV/'raw/mechanisms').glob('*_s10_o0.json')]
rows=[]
for r in mech:
 for v,z in r['metrics'].items():rows.append(dict(dataset=r['dataset'],variant=v,ACC=z['mean'][0],NMI=z['mean'][1],ARI=z['mean'][2],delta_ACC=z['mean'][0]-r['metrics']['base']['mean'][0]))
savecsv('mechanisms_per_dataset',rows);comp=[]
for v in sorted({r['variant'] for r in rows}-{'base'}):
 rs=[r for r in rows if r['variant']==v];comp.append(dict(variant=v,ACC=float(np.mean([r['ACC'] for r in rs])),**paired([r['delta_ACC'] for r in rs])))
if comp:
 adj=dd.holm([r['p'] for r in comp])
 for r,p in zip(comp,adj):r['p_holm']=p
 savecsv('mechanisms_summary',comp)
 lines+=['## 新运行的机制对照','',f'已完成 {len(mech)}/46 个原始数据集（完整 30 次锚点运行；覆盖不足时不外推 46 集均值）。','',markdown(comp,['variant','n','ACC','delta','ci_low','ci_high','p_holm']),'']
dups=[dict(dataset=r['dataset'],pseudo_views=r['total_pseudoviews'],unique=r['unique_pseudoviews'],unique_geometries=r['unique_geometries']) for r in mech];savecsv('duplicate_audit',dups)
pipe=[json.loads(p.read_text()) for p in (REV/'raw/pipeline').glob('*/*/summary.json')];pr=[dict(dataset=r['dataset'],method=r['method'],ACC=r['uniform_consensus'][0],NMI=r['uniform_consensus'][1],ARI=r['uniform_consensus'][2],seconds=r['seconds']) for r in pipe];savecsv('same_pipeline',pr)
if pr:lines+=['## 同预处理基线（仅列完整四几何×十种子）','',markdown(pr,['dataset','method','ACC','NMI','ARI','seconds']),'']
(REV/'REPORT_新增实验.md').write_text('\n'.join(lines)+'\n')
print('report generated',len(protocol),'cached pairs',len(mech),'mechanism datasets',len(pipe),'pipeline datasets')
