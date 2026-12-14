"""Separate published-result calibration, official-code execution and core validation."""
from pathlib import Path
import json,hashlib,subprocess
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';OUT=R/'raw/published_calibration'
registry={}
for p in sorted(OUT.glob('REGISTERED*.json')):registry.update(json.loads(p.read_text()))
selected={'FastMICE':('FastMICE','author OutdoorScene','official native fit'), 'SMVSC':('SMVSC','author Caltech101-20','official native fit'), 'FPMVS_equation_port':('FPMVS-CAG','author Caltech101-20','equation port; official core is P-code'), 'FPMVS_author_graph':('FPMVS-CAG saved graph','author Caltech101-20','author-saved graph readout'), 'EMVGC_LG':('EMVGC-LG','author MFeat','QP port plus selected native graph check'), 'FDAGF':('FDAGF demo','author YaleA','official native fit'), 'FDAGF_paper_grid':('FDAGF','author YaleA','full paper grid; mean of 50 complete fits'), 'LMVSC':('LMVSC','author Handwritten','official native fit'), 'UDBGL':('UDBGL','author OutScene','official native fit'), 'FMVACC':('FMVACC','author 3-sources','official native fit'), 'ALPC':('ALPC','author BBCSport','official demo settings, paper readout count'), 'RCAGL':('RCAGL','author Dermatology','official demo; numeric paper target unavailable')}
rows=[]
for tag,(method,data,kind) in selected.items():
 p=OUT/tag/'summary.json'
 if not p.exists():continue
 z=json.loads(p.read_text());key={'FPMVS_equation_port':'FPMVS','FPMVS_author_graph':'FPMVS','EMVGC_LG':'EMVGC_LG'}.get(tag,tag)
 rows.append(dict(method=method,dataset=data,paper_ACC=z['reference_ACC'],reproduced_ACC=z['ACC'],difference=z['difference'],runs=z['runs'],aggregation=z['selection'],evidence_type=kind,source=registry.get(key,{}).get('source',''),result=str(p.relative_to(ROOT))))
# Existing published-number calibrations are retained as historical evidence.
for method,paper,acc in [('MFLVC',99.1,99.3),('GCFAgg',99.2,99.2),('SCMVC',99.5,99.5)]:
 rows.append(dict(method=method,dataset='CIFAR10, historical calibration',paper_ACC=paper,reproduced_ACC=acc,difference=acc-paper,runs=1,aggregation='official settings and official seed',evidence_type='historical deep implementation calibration',source='DUET_results/raw/baselines/calibration.md',result='DUET_results/raw/baselines/calibration.md'))
host=R/'docs/legacy_validation/results/E0/crosscheck.json'
if host.exists():
 checks=json.loads(host.read_text());values=100*np.asarray([c['octave_reported_ACC'] for c in checks]);assert len(values)==40
 rows.append(dict(method='AEVC host of CVSP',dataset='Dermatology, historical diagnostic',paper_ACC=93.20,reproduced_ACC=values.mean(),difference=values.mean()-93.20,runs=40,aggregation='mean of 40 fixed-setting seed means',evidence_type='historical official AEVC seed diagnostic; precursor reference, not a CVSP journal-score reproduction',source='https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_Learn_from_View_Correlation_An_Anchor_Enhancement_Strategy_for_Multi-view_CVPR_2024_paper.pdf',result=str(host.relative_to(ROOT))))
 pd.DataFrame([dict(seed=int(c['file'].split('seed')[1].split('.')[0]),official_ACC=100*c['octave_reported_ACC'],port_ACC=100*c['port_e2e_ACC']) for c in checks]).to_csv(R/'tables/AEVC_historical_seed_diagnostic.csv',index=False)
pd.DataFrame(rows).to_csv(R/'tables/published_calibration.csv',index=False)
allcells=[]
for p in sorted(OUT.glob('*/summary.json')):
 z=json.loads(p.read_text());allcells.append({k:z.get(k) for k in ['experiment','reference_ACC','ACC','difference','runs','selection','scope']})
pd.DataFrame(allcells).to_csv(R/'tables/published_calibration_all_cells.csv',index=False)
methods=['coEM','FastMICE','EMVGC-LG','RCAGL','ALPC','MFLVC','GCFAgg','SCMVC','CVSP','SMVSC','FDAGF','FMVACC','LMVSC','FMGM','FPMVS-CAG','UDBGL','FMCNOF']
notes={'coEM':'自有 spherical co-EM 实现；原始 2004 文本实验的输入与公开数值尚未对应。','CVSP':'40 个随机初始化与官方 AEVC 核心对拍；最大目标相对差约 5.7e-16。代码宿主的历史固定配置均值为 84.64%，AEVC 前序论文参考为 93.20%；该诊断与 CVSP 期刊数字复现分列。完整 40 种子均保留。','FMGM':'保留官方源代码与 Octave 兼容改动；原始论文数值及对应作者输入尚未建立。','FMCNOF':'保留官方脚本的函数化版本；原始论文对应输入与数值尚未建立。'}
fmcnof=R/'raw/fmcnof_validation/validation.json'
if fmcnof.exists():
 f=json.loads(fmcnof.read_text());assert f['passed']
 notes['FMCNOF']=f"官方脚本与函数化移植在两组输入、{len(f['checks'])} 个独立种子条件上比较 F、目标序列、视图权重、锚点及预测，最大差 {f['maximum_difference']:.1e}；原论文对应输入和准确率目标尚未核对。见 raw/fmcnof_validation。"
lines=['# 17 个原始竞争方法的实现与发表结果校准','','本轮用作者提供的数据、公开配置和评价惯例增加原始实现校准。下表覆盖全部原始竞争方法；数值差值与证据类型分别列出。主基准仍使用统一冻结配置，不因校准结果替换配置。','','| 方法 | 新增或保留证据 | 状态 |','|---|---|---|']
for m in methods:
 rr=[r for r in rows if r['method']==m]
 if rr:
  x=rr[0];numeric=x['paper_ACC'] is not None
  info=(f"{x['dataset']}：公开 {x['paper_ACC']:.2f}%，实测 {x['reproduced_ACC']:.2f}%，差 {x['difference']:+.2f} 点；{x['evidence_type']}" if numeric else f"{x['dataset']}：实测 {x['reproduced_ACC']:.2f}%；{x['evidence_type']}")
  status='已完成公开数值对照' if numeric else '已运行官方 demo；未核对原论文数值'
 else:info=notes.get(m,'已注册作者数据、配置和公开参考值，原始实现正在运行。');status='核心/实现证据' if m in notes else '运行中'
 lines.append(f'| {m} | {info} | {status} |')
lines +=['','所有新校准的原始预测见 `revision/raw/published_calibration`，全配置表为 `revision/tables/published_calibration_all_cells.csv`。同一方法内的参数/读出选择遵循登记协议。MATLAB 与 Octave 的随机流及线性代数库可能产生不同轨迹；相同数字并不单独证明实现等价，核心对拍另列。','', 'FPMVS 的官方核心为 P-code，本机使用方程移植并单列作者已保存图的读出校准。深度方法完整校准表中的 Prokaryotic 与 GCFAgg/BDGP 差异仍保留。']
deep=R/'raw/deep_validation/validation.json'
if deep.exists():
 d=json.loads(deep.read_text());lines +=['','新增官方深度组件对拍：MFLVC、GCFAgg、SCMVC 各检查两组输入，在相同权重下比较前向结果、训练损失、梯度及一次 Adam 更新。'+str(sum(c['passed'] for c in d['checks']))+'/'+str(len(d['checks']))+' 组通过；结果与源文件哈希见 `raw/deep_validation/validation.json`。该检查与完整训练协议校准分别记录。']
(R/'docs/CALIBRATION_逐方法.md').write_text('\n'.join(lines)+'\n')
manifest=[]
for p in sorted((R/'calibration_data').glob('*.mat')):manifest.append(dict(file=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
(OUT/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Calibration summaries:',len(rows),'selected records;',len(allcells),'all-cell records')
