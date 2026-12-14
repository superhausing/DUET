# 17 个原始竞争方法的实现与发表结果校准

本轮用作者提供的数据、公开配置和评价惯例增加原始实现校准。下表覆盖全部原始竞争方法；数值差值与证据类型分别列出。主基准仍使用统一冻结配置，不因校准结果替换配置。

| 方法 | 新增或保留证据 | 状态 |
|---|---|---|
| coEM | 自有 spherical co-EM 实现；原始 2004 文本实验的输入与公开数值尚未对应。 | 核心/实现证据 |
| FastMICE | author OutdoorScene：公开 69.85%，实测 68.48%，差 -1.37 点；official native fit | 已完成公开数值对照 |
| EMVGC-LG | author MFeat：公开 88.53%，实测 89.41%，差 +0.88 点；QP port plus selected native graph check | 已完成公开数值对照 |
| RCAGL | author Dermatology：实测 94.13%；official demo; numeric paper target unavailable | 已运行官方 demo；未核对原论文数值 |
| ALPC | author BBCSport：公开 95.12%，实测 94.67%，差 -0.45 点；official demo settings, paper readout count | 已完成公开数值对照 |
| MFLVC | CIFAR10, historical calibration：公开 99.10%，实测 99.30%，差 +0.20 点；historical deep implementation calibration | 已完成公开数值对照 |
| GCFAgg | CIFAR10, historical calibration：公开 99.20%，实测 99.20%，差 +0.00 点；historical deep implementation calibration | 已完成公开数值对照 |
| SCMVC | CIFAR10, historical calibration：公开 99.50%，实测 99.50%，差 +0.00 点；historical deep implementation calibration | 已完成公开数值对照 |
| CVSP | 40 个随机初始化与官方 AEVC 核心对拍；最大目标相对差约 5.7e-16。代码宿主的历史固定配置均值为 84.64%，AEVC 前序论文参考为 93.20%；该诊断与 CVSP 期刊数字复现分列。完整 40 种子均保留。 | 核心/实现证据 |
| SMVSC | author Caltech101-20：公开 61.32%，实测 61.78%，差 +0.46 点；official native fit | 已完成公开数值对照 |
| FDAGF | author YaleA：公开 89.09%，实测 79.27%，差 -9.82 点；full paper grid; mean of 50 complete fits | 已完成公开数值对照 |
| FMVACC | author 3-sources：公开 60.37%，实测 54.57%，差 -5.80 点；official native fit | 已完成公开数值对照 |
| LMVSC | author Handwritten：公开 91.65%，实测 92.55%，差 +0.90 点；official native fit | 已完成公开数值对照 |
| FMGM | 保留官方源代码与 Octave 兼容改动；原始论文数值及对应作者输入尚未建立。 | 核心/实现证据 |
| FPMVS-CAG | author Caltech101-20：公开 65.47%，实测 64.84%，差 -0.63 点；equation port; official core is P-code | 已完成公开数值对照 |
| UDBGL | author OutScene：公开 67.78%，实测 62.05%，差 -5.73 点；official native fit | 已完成公开数值对照 |
| FMCNOF | 官方脚本与函数化移植在两组输入、20 个独立种子条件上比较 F、目标序列、视图权重、锚点及预测，最大差 0.0e+00；原论文对应输入和准确率目标尚未核对。见 raw/fmcnof_validation。 | 核心/实现证据 |

所有新校准的原始预测见 `revision/raw/published_calibration`，全配置表为 `revision/tables/published_calibration_all_cells.csv`。同一方法内的参数/读出选择遵循登记协议。MATLAB 与 Octave 的随机流及线性代数库可能产生不同轨迹；相同数字并不单独证明实现等价，核心对拍另列。

FPMVS 的官方核心为 P-code，本机使用方程移植并单列作者已保存图的读出校准。深度方法完整校准表中的 Prokaryotic 与 GCFAgg/BDGP 差异仍保留。

新增官方深度组件对拍：MFLVC、GCFAgg、SCMVC 各检查两组输入，在相同权重下比较前向结果、训练损失、梯度及一次 Adam 更新。6/6 组通过；结果与源文件哈希见 `raw/deep_validation/validation.json`。该检查与完整训练协议校准分别记录。
