"""Write the delivery guide and reviewer-response index from current coverage."""
from pathlib import Path
import json,pandas as pd
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';state=json.loads((R/'STATUS.json').read_text())
def n(pattern):return len(list((R/'raw').glob(pattern)))
p=state['pipeline'];mech=state['mechanism_datasets'];sens=state['sensitivity_cells'];cv=state['cvsp_oracle_refit_datasets'];noi=n('noise_weighting/*_s10_o0.json');nuis=n('shared_nuisance/*_s10_o0.json')
coverage=[
 ('M1','同平滑几何与十种子共识；DUET-lite；图滤波基线',f'coEM {p["coem"]}/46，CVSP {p["cvsp"]}/46，FastMICE {p["fastmice"]}/46，SCMVC {p["scmvc"]}/46；机制 {mech}/46；MvAGC/SMC 各 8/8','tables/fair_pipeline_summary.csv；tables/graph_filter.csv'),
 ('M2','开发暴露、冻结外部迁移、同基准全局选参',f'5 个迁移任务×3 个方法；4 个来源无已知开发使用；全局选参按配置身份匹配','docs/FROZEN_PROTOCOL.md；tables/external_transfer.csv；tables/global_configuration_symmetric.csv'),
 ('M3','共享嵌入下替换加权准则；硬选择；噪声加权','机制 '+str(mech)+'/46；新增噪声条件 '+str(noi)+'/12；既有单教师本来就是均匀权重','tables/mechanisms_summary.csv；tables/noise_weighting_per_dataset.csv'),
 ('M1/M3-噪声公平输入','co-EM/CVSP 共享四种平滑几何与十种子共识的噪声对照',str(state.get('noise_same_pipeline_conditions',0))+'/24 新增条件，清洁条件复用既有拟合','raw/noise_pipeline；tables/noise_same_pipeline_summary.csv'),
 ('M4','排除同源原始视图；完整去重；共享干扰','机制 '+str(mech)+'/46；共享干扰 '+str(nuis)+'/15','tables/source_overlap_diagnostics.csv；tables/shared_nuisance_per_generation.csv'),
 ('M5','逐集 regret、隐藏项、NMI 代理项与界','46/46；代码逐运行断言界不小于实际 regret','tables/theory_bound_per_dataset.csv；论文理论节'),
 ('M6a–c','统一种子共识、单次与共识 oracle、全局配置','775 个缓存组合；coEM 完整 46 集×3 配置；CVSP 共识复拟 '+str(cv)+'/46','tables/factorial_protocol.csv；tables/cvsp_protocol.csv；docs/baseline_cache_manifest.json'),
 ('M6d','实现校准与公开论文结果核对','新增作者数据与公开协议校准；深度组件 6 组及 FMCNOF 官方脚本 20 组对拍；FDAGF 论文全网格 600 次；保留 CVSP/LMVSC/MvAGC/SMC 数值校验','docs/CALIBRATION_逐方法.md；tables/published_calibration.csv；raw/fmcnof_validation；docs/legacy_validation'),
 ('M6e–f','CPU 全流程计时、三组独立锚点种子及成对基线',str(n('cpu_reference/*.json'))+'/3 CPU；'+str(state['global_seed_datasets'])+'/6 全流程种子任务；基线新增种子块 '+str(state.get('paired_seed_conditions',0))+'/24','raw/cpu_reference；tables/global_seed_variation.csv；tables/paired_seed_summary.csv'),
 ('M7','参数免选参类、近期噪声基线、通用集成、基线几何',f'AMGL {n("amgl/*.npz")}/46；COMIC {n("comic/*.npz")}/8；COMIC 给定 k 读出 {state.get("comic_known_k_datasets",0)}/8；SimpleMKKM {n("simplemkkm/*.npz")}/8；MVCAN {state["mvcan_noise_conditions"]}/9 噪声条件；通用共识 {mech}/46','tables/parameter_free_baselines.csv；tables/noise_matched_consensus.csv；tables/competitor_geometry_gap.csv'),
 ('m1–m3','术语、初始 ridge、SVD 度归一说明','标题与图已改写；ridge 纳入机制控制；明确 SVD 前无锚点度归一','论文 method/theory；raw/numerical_audit.json'),
 ('m4','参数敏感性覆盖全部任务',f'{sens}/414 个参数×任务单元','tables/sensitivity_all_cells.csv'),
 ('m5','ACM 划分、类别不平衡、同源任务影响','46 集多数类率；ACM 两两匹配/NMI；数据集/家族/领域三种统计单位','tables/ACM_pairwise_partitions.csv；tables/grouped_robustness.csv'),
 ('m6','高类别数的最终表示压缩及投影随机性',str(state['compression_datasets'])+'/3 预设任务；'+str(state.get('compression_stability_datasets',0))+'/3 任务完成五个投影种子；同一已拟合表示对照','raw/compression；raw/compression_stability'),
 ('m7–m12','CD 图、默认设置、读出来源、框架图与原始结果','CD 图与统计表保留；两阶段框架图重绘；预测、来源和构建脚本随包提供','论文；docs/baseline_cache_manifest.json；raw/baseline_predictions'),
 ('R3-ANN','大规模 ANN 与精确近邻对照',str(state['ann_conditions'])+'/4 条件（两数据集×两后端）','raw/ann'),
 ('R3-图像域','同后端 FastMICE 的逐领域输入对照；图像域排除同源视图、去重及融合控制','六领域配对汇总；各行标注实际任务数；原始对照全部保留','tables/fastmice_by_domain.csv；tables/mechanisms_by_domain.csv；docs/domain_analysis.json')]
lines=['# 审稿意见与新增证据对应表','','每项列出实际产物及当前完成数量。计划、代码文件和已完成运行分别计数。','', '| 意见 | 补充内容 | 完成范围 | 证据 |','|---|---|---|---|']
lines+=['| '+' | '.join(row)+' |' for row in coverage]
lines+=['','M6(d) 的“每个原始竞争方法至少复现一个公开论文准确率”尚未全部建立。现有证据区分公开结果校准、核心数值对拍和固定参数迁移；不把三者合并为全部发表数字已复现。服务器无 MATLAB 许可，部分原始实现、原始输入或作者随机流未能逐项对应。相关方法仍提供实际运行输出及来源记录。','']
(R/'COVERAGE_审稿对应.md').write_text('\n'.join(lines))
intro='''# DUET 修订实验包

本轮围绕几何融合的实际收益补充公平输入、图数据、噪声、机制、迁移和效率实验，
并更新论文正文与补充材料。读者可从修订论文进入结论，再由表格追溯到每次运行的预测。

已有完整对照：全部 46 集上，DUET 为 66.08% ACC；共享输入处理后，
CVSP 为 62.29%，coEM 为 64.87%，DUET 分别高 3.79 和 1.21 点。
八个图任务上，DUET 对 SMC 为 7 胜 1 负；六个任务加入两路高斯噪声后，
DUET 保持 80.02% ACC，固定单几何、同口径共识的 coEM 为 59.09%。这些数字对应具体协议，区间和逐集结果一并保留。

'''
shared_path=R/'tables/noise_same_pipeline_summary.csv'
if shared_path.exists():
 shared=pd.read_csv(shared_path)
 complete=shared[(shared.metric=='ACC')&(shared.noise_views==2)&(shared['n']==6)].set_index('method')
 if {'coem','cvsp'}.issubset(complete.index):
  intro=intro.replace('DUET 保持 80.02% ACC，固定单几何、同口径共识的 coEM 为 59.09%。',
   f'DUET 保持 {complete.loc["coem","DUET"]:.2f}% ACC；同样共享四种平滑几何和十种子共识后，co-EM 与 CVSP 分别为 {complete.loc["coem","baseline"]:.2f}% 和 {complete.loc["cvsp","baseline"]:.2f}%。')
backend_path=R/'tables/fastmice_backend_matched_summary.csv'
if backend_path.exists():
 backend=pd.read_csv(backend_path)
 if len(backend) and int(backend.iloc[0]['n'])==46:
  result=backend.iloc[0]
  intro+=f'固定数值库和共识读出后，共享几何流程使 FastMICE 的平均 ACC 从 {result.native_ACC:.2f}% 提高到 {result.four_geometry_ACC:.2f}%，增益 {result.delta:.2f} 点，体现输入几何处理的可迁移价值。\n\n'
links='''- 修订论文：[`main.pdf`](DUET_supplement/DUET_TPAMI_paper/main.pdf)
- 补充材料：[`supplement.pdf`](DUET_supplement/DUET_TPAMI_paper/supplement.pdf)
- 审稿回复：[`revision/RESPONSE_TO_REVIEWERS.pdf`](revision/RESPONSE_TO_REVIEWERS.pdf)
- 新增实验报告：[`revision/REPORT.md`](revision/REPORT.md)
- 审稿逐项对应：[`revision/COVERAGE_审稿对应.md`](revision/COVERAGE_审稿对应.md)
- 完成数量：[`revision/STATUS.json`](revision/STATUS.json)
- 原始预测核验：[`revision/VALIDATION.json`](revision/VALIDATION.json)
- 文档脉络与冻结规范：[`revision/docs`](revision/docs)

复算表格和图片：`python run_revision.py summaries`。
从已发布预测重算指标：`python run_revision.py verify`。
继续指定实验：`python run_revision.py mechanisms`（其他任务见 `--help`）。
重跑全部流程：`python run_revision.py all`；程序会复用完整输出。
依赖版本见 `revision/requirements-lock.txt`，Octave 基线还需要 statistics、optim 包及 OpenBLAS；LaTeX 构建使用 TeX Live。完整环境快照保留在 `revision/docs/environment-pip-freeze.txt`。
数据文件、官方依赖源码及其许可证、来源/哈希记录随包提供。
三个压缩任务的原始拟合表示也保留在 `revision/raw/compression_inputs`，可直接复算投影和维度压缩实验，无须先重训模型。

本轮新增原始结果在 `revision/raw`；`DUET_results/raw` 为保留的历史结果。
历史数值审计与已经替换的预处理试跑放在 `implementation_history`，不进入当前汇总。
逐方法的公开结果校准、原始实现与数值对拍见 `revision/docs/CALIBRATION_逐方法.md`。
SCMVC/FastMICE 及三预算 CVSP 对完全相同输入和相同种子的确定性拟合可复用已有预测或嵌入；共识中仍保留四种几何的原有次数和权重。独立重复拟合验证、逐项复用核验及实际新增耗时见 `revision/docs/checkpoint_reuse_audit.json`、`revision/tables/checkpoint_reuse.csv`。
'''
(ROOT/'README_修订版.md').write_text(intro+links)
print('delivery documentation updated')
