# R2-ATTRIBUTION-003 实施与科学合同

2026-12-10 · MULTIDAG · 本地实施与 CPU 合成资格通过 · Test HOLD

## 裁决与范围

本次交付为 V2-R03-BCE（Base-view Cross-Entropy）准备一条 Protocol A seed100 归因轨迹。冻结 V1 Best 为 ACC 70.918367%、W-F1 70.591627%、695/980。正式 R03 Best E11 为 ACC 71.224490%、W-F1 70.848135%、698/980，增加 0.306122 pp 和 0.256508 pp，裁决为 **REVIEW**。以上正式结果与下面的 R03 证据来自本任务的科研裁决。

R03 的 30 轮记录包含 210 次成功更新、144,900 个主任务曝光、138,900 个合法同人历史曝光、210 个匹配批、209 项相邻 RNG 匹配和原历史初始化。相对于 V1，R03 修复 6、损害 3，预测一致 970/980。SHIFT、STABLE、NO_HISTORY 净变化分别为 0、+3、0。R03 自身参照到 FULL 修复 34、损害 19，SHIFT 为 10/8，STABLE 为 24/11。救错 Hinge 支持/激活为 16,877/13,670，保对为 122,023/3,048。救错累计 Hinge 损失约占 93.58%，梯度归因仍待对照检验。

| 权威输入 | 本地核验 |
| --- | --- |
| Git 基点 `97b438f270d7ef6e7a4274398f3929f7cec0b80d` | HEAD 与 MULTIDAG guard 通过。查看了原实际执行入口、V1 认证、R03 实现与选点/归档代码 |
| `R2-RESEARCH-003_HANDOFF.zip` | SHA256 `29f2776312b7101701759d12880cc44da72e67f89104c77e74f4731399156e2d`，13 项内容 SHA 通过。使用最小实验和梯度合同 |
| `R2-IMPLEMENTATION-003_HANDOFF.zip` | SHA256 `cae15028475d56d7868acf74ba0607ad6f5c8a40133e5f7c19b638741ef0bdf0`，51 项内容 SHA 通过。使用原合同、资格、快照与操作手册 |
| `R2-PREFLIGHT-003_HANDOFF.tar.gz` | 本地未定位。正式 R03 分析归档按原规范内嵌结构与 GPU 预检回执，BCE 远端认证会核对这两份回执及其哈希 |
| `r2_v2_r03_seed100_01.tar.gz` | 本地未定位。批准 SHA256 `534e81ec226250a82267ae0187a36a70583aa6cad5c3e215e27502c627663112`。远端静态预检要求原始归档及 V1 两份历史归档 |

## 计算、梯度与工程边界

$$
J = L_{\mathrm{main}} + 0.10L_T + 0.10L_{AV} + 0.10L_b,
\quad R_b=R_c+R_o,\quad u=C_\phi^0(R_b),
\quad L_b=\frac{\sum_i g_i\mathrm{CE}(u_i,y_i)}{N}.
$$

`N` 来自原主任务有效目标计数。`g_i` 取有效目标且存在合法同人严格前驱的交集。R03 的精确历史来源分解确定当前源和异人严格过去源。参照 MLP 复用原可微仿射与激活，跳过分类器 Dropout。参照 CE 更新共享分类器和表示。孤立目标的同人过去源及未来源梯度为零。空支持直接保留原 L0 对象和图。BCE 路径构造一份参照分类器图，并记录支持、参照正确数和未归一化 CE 和。BCE 训练与轨迹中的 Hinge 计算均为零次。对照分析里的历史 Hinge 字段只来自 R03 正式训练记录。

新 YAML 固定参照权重 0.10 并注册独立任务、checkpoint、输出及分析身份。BCE 通过小型适配复用 R03 的主 FULL 路径、Dropout 0.4、静态支持、更新审计、选点、checkpoint、恢复和发布。模型参数、部署投影与状态字典沿用 P-Track。Train 100 段/4,830、Dev 20 段/980，原采样带、seed100 随机初始化、FP32、30 轮和 210 次成功更新。AdamW 使用 lr 0.0005、betas (0.9, 0.999)、eps 1e-6、wd 0、foreach=False、全局裁剪 5。Best 依 Dev 未舍入 W-F1 最大、硬标签 CE 最小、epoch 最早排序。E30 按原 30 轮预算另存。合成 OFF 使用同一 BCE YAML 的临时副本切换 `enabled: false`，正式门禁要求 ON。

R03 的共享调用点保留原默认目标及证据格式。原 R03 配置、目标函数、V1 源码、正式模型权重及历史输出保留。改动仅限 Git 白名单；代码按当前批准基点交付，正式 BCE 另需核验本轮实际获批的提交 SHA。

## 资格与验证

在 Windows Conda `m3ed_mmgcn`（Python 3.9.25，Torch 2.6.0+cpu）运行以下命令。

```powershell
python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/v2_r03_bce tests/models/multidag_cl/v2_r03
```

- **5 项 BCE、11 项原 R03 通过。** 独立 FP64 矩阵历史分解、全局分母、确定性分类器、CE 及逐参数梯度对照通过。原 R03 参照 logits、参照 CE 及 `L0 + 0.10 L_b` 梯度逐位匹配。测试用例中 R03 Hinge 的孤立梯度非零，能够检出误接入。无历史支持保留 L0 图。
- 合成 FULL logits、主 Dropout 调用和 RNG 完全一致。连续两轮与 E1 暂停后恢复的 Best/Last 模型、AdamW、选点、采样、更新标量与 RNG 链一致。模拟训练提交后分析发布中断，分析恢复从已提交结果重新导出。
- 新旧 R03 两轮合成快照的预测、端点指标、曲线、采样带及支持回执字节一致。逐批记录排除耗时列后完全一致。
- 用合成端点模拟正式三模型分析接口。逐组核对固定交集、修复和损害、Bootstrap、15 组类别对及三臂轨迹。回读能识别固定交集表的错误人数。真实 A 人口、V100 环境、首批实机 RNG 和实际资源峰值由远端预检确认。
- 冻结 DESIGN_003 模型、R01-R 模型与 R02-CS 配对专项共 **35 项通过**。

归档内 `evidence/` 包含实际测试日志、合成资格/恢复回执、读回验证及 Git diff 摘要。Matplotlib/Pyparsing 的旧弃用告警保存在日志中。合成数据及证据只用于本地资格。

## 正式分析与科研裁决

正式归档中的 `overall_metrics.csv` 对 V1 FULL、R03 FULL、BCE FULL 给出各自 Best 和 E30 的 ACC、W-F1、Macro-F1、UAR、NLL、Brier 和 ECE（10 个等宽区间）。R03、BCE 同时保留各自去同人严格过去参照的逐话语 logits、概率及分类。历史 V1/R03 端点与轨迹复用已认证归档。带 arm 的三份 `comparison_*.csv` 区分固定权重 Fit/Dev 硬 CE 与实际训练目标，保留 30 轮及逐步记录。对比图按 epoch 绘制。端点分析保留六类、15 组类别对、混淆、上一同人情绪预测错误、成对修复/损害/净变化，以及 SHIFT/STABLE/NO_HISTORY。配对对话 Bootstrap 使用原 2,000 次、seed7100。

`fixed_reference_protection.csv` 在每个端点对 R03 与 BCE 参照均正确的固定交集计算两种 FULL 的保对、损害和配对差。报告完整人口、两个参照各自正确数、交集人数和覆盖，含聚合、历史可用、SHIFT/STABLE/NO_HISTORY 和六类。交集无样本的估计留空，记录可计算的 Bootstrap 抽样数。`protection_population.csv` 可逐话语复核交集。单臂 FULL 相对自身参照的变化受参照能力影响，归因比较同时查看固定交集与参照本身的结果。V1 去同人参照权重可用性待远端核验，该推理需独立授权。

BCE 对冻结 V1 的 ACC 与 W-F1 均增加至少 0.5 pp 才满足 GO 下限，沿用原 REVIEW/STOP 与 STRONG_GO 规则。BCE 超过 R03 只提供边际归因信息，正式版本晋级仍按原门槛和独立裁决。若两条路线均未达到所需收益，结束本轮相近辅助目标搜索，交独立研究裁决。

| 状态 | 本轮结果 |
| --- | --- |
| 本地实施 / CPU 合成资格 | PASS |
| 真实历史归档认证 / V100 预检 | 待远端授权及资产 |
| 正式训练 / 真实推理 / Protocol B | 0 次 |
| 正式 BCE 分析 / 科研裁决 | 待正式授权与结果 |
| Test / Git 同步 | HOLD，五项计数均为零 / 尚未提交或推送 |
