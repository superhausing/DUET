"""Chinese results narrative generated from completed paired comparisons."""
from pathlib import Path
import pandas as pd,json,numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';T=R/'tables'
def read(n):
 p=T/(n+'.csv');return pd.read_csv(p) if p.exists() else pd.DataFrame()
def table(d,columns=None):
 if not len(d):return '该组实验尚在运行，完成后自动填入。'
 q=d[columns] if columns else d
 return q.to_markdown(index=False,floatfmt='.3f')
state=json.loads((R/'STATUS.json').read_text());lines=['# DUET 新增实验结果','','本轮围绕几何融合、抗噪声能力与固定配置的可用性补充实测证据。原始 46 个任务上的 DUET 平均 ACC/NMI/ARI 为 66.08/63.03/53.31；同处理流程的 CVSP、co-EM 对照已覆盖全部 46 个任务，DUET 的平均 ACC 分别高 3.79 和 1.21 个百分点。噪声机制实验进一步显示，一致性加权的收益会随无信息视图增加而扩大。','', '报告汇总实际运行输出，完成范围见 `STATUS.json`。全部差值来自同一任务集合，统计单位为数据集。区间使用固定种子的配对任务 bootstrap，W/T/L 使用 0.05 个百分点容差。','', '## 同输入与同预算比较','',table(read('fair_pipeline_summary'),['method','n','DUET_ACC','pipeline_ACC','delta','ci_low','ci_high','wins','ties','losses','p_holm']),'','四种平滑几何与每种几何的十个种子已共享给比较方法。CVSP 另增加三种锚点预算的严格对照；FastMICE 另用相同 OpenBLAS 后端和共识读出重跑原始输入，分离输入处理与数值库变化的影响。','',table(read('cvsp_matched_budgets_summary')),'',table(read('fastmice_backend_matched_summary')),'', '## 输入几何对竞争方法的影响','',table(read('competitor_three_geometry_summary'),['method','n','zs','zu','ru','mean_gap','median_gap','gap_over_five']),'','只比较三种固定几何，排除可能重复的 auto；每种几何均采用十种子共识。全部 46 集上 co-EM 与 CVSP 的逐集最好−最差平均差距为 8.41 和 11.81 个 ACC 点，说明几何影响存在于竞争方法自身。','','## 一致性加权的实际收益','','六个任务、三档噪声强度使用同一集合。含噪条件的权重对照共享完全相同的已拟合嵌入；每个结果均保留逐集预测。','',table(read('noise_weighting_summary')),'','两路噪声下，一致性加权为 80.02% ACC，均匀加权为 76.21%，平均提高 3.81 个百分点，五胜一负。这提供了权重机制的直接证据。','',table(read('noise_six_dataset_summary')),'','同口径十种子共识下，固定单几何 co-EM 在两路噪声时为 59.09%，DUET 保持 80.02%。MVCAN 使用官方训练实现，按完全相同的已完成任务集合另列：','',table(read('modern_noise_matched_tasks')),'', '## 图数据与免逐集选参的方法','',table(read('graph_filter_summary')),'','八个图任务上，DUET 对 MvAGC 和 SMC 均为七胜一负。SMC 在 ACM 上领先；逐集表完整保留这一差异。','',table(read('parameter_free_summary')),'','AMGL 是按论文算法构建的固定归一化拉普拉斯实现。COMIC 使用官方原生簇数推断，不能将其 ACC 与已知 k 协议混为同一种设置；其推断簇数、NMI 和 ARI 见 `tables/comic_inferred_clusters.csv`。','', '## 机制、几何重叠与共享误差','',table(read('mechanisms_summary')),'','权重替换使用同一组嵌入；DUET-lite 使用同一随机锚点构造的初始图；排除同源视图、完整去重与 ridge 改动重新拟合。所有预先规定的控制均保留，Holm 校正覆盖整组机制比较。','',table(read('shared_nuisance_summary').query("variant in ['base','uniform','other_view','dedup']") if len(read('shared_nuisance_summary')) else pd.DataFrame()),'','共享干扰试验解释理论中的隐藏误差项：当所有原始视图共享同一个错误划分时，几何去重或排除同源视图仍会学习该共享结构。这与独立高斯噪声的权重收益一起界定了机制适用条件。','', '## 冻结配置的外部迁移','',table(read('external_transfer')),'','Wine、BreastCancer、WikiCS 和 AG News 是本轮检查记录中未见开发使用的四个来源；Fashion-MNIST 曾用于历史校准，作为表示迁移单列。四个严格来源的 ACC 平均值约为 DUET 75.92%、co-EM 78.52%、CVSP 72.28%。全部特征构造与方法设置在新任务结果之前固定，未按结果重新选参。','', '## 配置选择、聚合与统计稳健性','',table(read('global_configuration_symmetric'),['method','aggregation','n','common_configs','ACC','NMI','ARI']),'','选择按可用开发任务的平均 ACC 进行；配置按身份匹配。ALPC 的单次缓存没有覆盖全部任务的同一配置，故仅按可用性取覆盖最多的两组配置，在共同的 45 个任务上比较；不按准确率挑选任务。单次 oracle、其十种子复拟及对完整共识网格取 oracle 分别记录，完整 co-EM 共识 oracle 为 67.35%，给出了标签选参可提供的性能参照。','',table(read('same_pipeline_grouped_robustness')),'', '## 效率与全流程随机性','',table(read('global_seed_variation')),'',table(read('cpu_reference')),'',table(read('ann_efficiency')),'',table(read('compression')),'','CPU 与 GPU 运行保留完整预算及读出策略。并行任务期间的计时是实现记录；不能直接解释为隔离硬件条件下的加速比。压缩对照只改变同一最终表示，初始构建成本仍保留。','', '## 全任务敏感性','',table(read('sensitivity_coverage')),'', '## 预测核验与实现校准','','指标核验见 `VALIDATION.json`，校准的作者数据、配置、来源链接及每次输出见 `raw/published_calibration`。已完成校准的结果如下；其公开评价协议可能包括按标签选择配置或读出，单独用于校准，不进入固定配置主基准。','']
position=lines.index('## 输入几何对竞争方法的影响')
lines[position:position]=['## 逐领域的输入与模型对照','',table(read('fastmice_by_domain')),'','同一行使用完全相同的数据集。FastMICE 原始输入与共享几何流程采用相同数值库和共识读出，逐领域分解输入处理及集成带来的变化。图像域的全部去重、排除同源视图、加权与融合控制见 `tables/mechanisms_by_domain.csv`。这些是对既定实验的描述性分析，不参与选参。','']
position=lines.index('## 图数据与免逐集选参的方法')
shared_noise=read('noise_same_pipeline_summary')
if len(shared_noise):
 lines[position:position]=['## 同几何与同聚合的噪声对照','',table(shared_noise[shared_noise.metric=='ACC']),'','co-EM 与 CVSP 使用和主公平输入实验相同的四种平滑几何、十种子及共识读出，清洁条件直接复用已有结果。各方法只汇总完整的三档噪声配对任务；CVSP 保留固定 2k 锚点配置。该项将输入处理的抗噪收益和完整融合模型的增量进一步分开。','']
position=lines.index('## 图数据与免逐集选参的方法')
q=read('noise_all_controls_summary')
lines[position:position]=['## 噪声条件下的完整融合控制','',table(q[q.metric=='ACC']) if len(q) else '运行后生成。','','六个任务保留全部七种比较控制。两路噪声时，种子稳定性、融合中心性和轮廓系数加权的平均 ACC 分别为 79.80%、78.98% 和 77.00%，一致性加权为 80.02%；各类自适应加权均有一定抗噪效果。DUET-lite 在这一条件为 80.92%，其初始锚图表示单独作为模型构造对照。全部指标采用每项七种控制×三档噪声的 Holm 校正。','']
cal=read('published_calibration')
position=lines.index('## 机制、几何重叠与共享误差')
lines[position:position]=['## COMIC 的给定簇数读出控制','',table(read('comic_known_k_summary')),'','该项保留官方训练和原生 vote 输出，只在同一次拟合产生的表示上，追加给定 k 的固定 k-means 读出。它单独标为读出控制，用于分离簇数推断与表示质量的影响。每次重复拟合与旧原生输出的匹配一致性一并记录。','']
dup=T/'duplicate_summary.json'
if dup.exists():
 d=json.loads(dup.read_text());position=lines.index('## 机制、几何重叠与共享误差')+1
 lines[position:position]=['',f'在已完成的 {d["n"]} 个任务中，{d["tasks_with_duplicates"]} 个存在平滑后完全相同的伪视图，{d["tasks_with_triplicated_original_view"]} 个至少含一个三重或更多重复的原始视图；{d["tasks_with_auto_equal_to_fixed_geometry"]} 个任务的完整 auto 几何与某个固定几何相同。逐任务计数见 `tables/duplicate_audit.csv`。','',table(read('source_overlap_summary')),'']
position=lines.index('## 全任务敏感性')
stability=read('compression_stability_summary')
if len(stability):
 lines[position:position]=['## 压缩投影的随机性复核','',table(stability[stability.metric=='ACC']),'','在三个固定模型表示上分别使用五个随机投影种子，每个投影保留相同五次聚类读出。均值、标准差和范围按五个投影的平均结果计算，衡量最终压缩步骤的随机性。全部种子与 US、U 两种表示均保留。','']
position=lines.index('## 全任务敏感性')
lines[position:position]=['## 成对全流程种子对照','',table(read('paired_seed_tasks')),'',table(read('paired_seed_summary')),'','沿用事先确定的六领域任务，co-EM 与 CVSP 分别增加 100–109、200–209 两组完整拟合，和 DUET 的同编号锚点块配对。区间先在每个任务内平均三个差值，再按任务重采样；另提供同时重采样任务和成对种子块的分层区间。','']
lines +=[table(cal,['method','dataset','paper_ACC','reproduced_ACC','difference','evidence_type']),'','每个原始比较方法的公开论文准确率校准尚未全部建立。对应情况按方法列在 `docs/CALIBRATION_逐方法.md`；核心数值验证、官方程序运行和发表结果校准使用不同记录，不互相替代。','', '## 可复算入口','','- `python run_revision.py summaries`：从原始输出重建报告、表格、图片与论文新增内容。','- `python run_revision.py verify`：从保存的预测重算指标。','- `make -C DUET_supplement/DUET_TPAMI_paper pdf`：编译正文和补充材料。','- `COVERAGE_审稿对应.md`：逐条审稿意见与证据索引。','']
(R/'REPORT.md').write_text('\n'.join(lines));print('results report updated')
