# R2-IMPLEMENTATION-004

2026-12-10 · MULTIDAG · V2-R04 · Test HOLD

## 科研合同

冻结基点 `be6faf129bc22ec47ee106fca0d71f4be5091acd`，批准分支 `feat/multidag-cl-paper-reimplementation`。权威设计为 `R2-RESEARCH-004_HANDOFF.zip`，SHA256 `ec421b2d0956de7b9276c3bac689af100126c03a0995f6ef6c1dff700843d2b3`，项目内 9 项内容散列逐一通过。另读取 V1 冻结接口、CHAIN04、R2-GENERALIZATION-001 的 24 项校验和 R03、BCE 工程交接。研究包 `01` 的 PM-TRE 内容按历史方法说明使用。R03、BCE 正式归档沿用研究包登记的历史身份。本地 `history-check` 实际返回 `ASSET_UNAVAILABLE`，缺少原 seed100 与 paired5seed 两份正式 V1 归档。

冻结 V1 的中心化历史有限差分 L2 中位数为 0.14966160613993923，4576/4830 条至少一个中心化分量超过 1e-5。R04 将来源交互显式放入第二个 ReLU 前，增加连续跨轮混合偏导，用于检验同人有符号偏离和他人严格过去能否改善六类判别。性能及 SHIFT 机制主张等正式数据许可后的 Protocol A 结果。V1 保持 FROZEN，R01-R/R02-CS 为 STOP_PRESERVE，R03/R03-BCE 为 REVIEW_PRESERVE，辅助损失系列关闭。

原 384D $h_0$ 依次包含 A96、V64、T160 和 TA/TV 交互 64。两个说话人槽的严格前缀和取自原 C0 载荷，新增 A/V/T 模态计数。按各槽与模态取 $\mu=F/\max(1,N)$，同人输入为当前与历史均可见时的 $p-\mu$，他人输入为其可见历史均值。两者都为 320D。三条路径共用 `R04.condition` 与 `R04.classify`。

- $u=\tanh(P_C h_0)$，$d=\tanh(P_S\delta)$，$e=\tanh(P_O o)$。
- $q_S=u\odot d$，$q_O=\frac12(u+q_S)\odot e$。
- $B'=W_2\operatorname{ReLU}(W_1R+b_1)+b_2+J_Sq_S+J_Oq_O$。仍使用第二个 ReLU、一次原 0.4 Dropout、原最后仿射和原有效掩码。
- L0 为原主硬标签 CE 加 0.10 文本 CE 和 0.10 音视 CE。三个原支持分母保留，同一优化器训练全部矩阵。先核对裁剪前共享梯度，再按照全局 5 的裁剪合同更新。
- 初始化为原共同 V1 起点和隔离 CPU generator `10000404`。依次采样三张 $P$，各用自身 fan-in 的 Uniform 区间。两张 $J$ 精确零。ON 的 checkpoint 有独立训练与部署 schema。OFF 直接构造原 `DeepIntegrated003` 和原 `CandidateRuntime`，部署用 `PTrack`。

现有 V1、TrackCore、L0、R03、BCE 与 CHAIN04 源文件均保持原字节。R04 的 Dense 调用原残差编码器、交互、邻接、关系及 TrackCore。Scan 使用原 `strict_scan` 递推、系数和关系读出，并将递推中的原 C0 直接用于新增条件。Step 在输出后写入 C0–C3 与六个计数。状态为 3072 FP32 加 6 int64，共 12,336 bytes，另计原轮数、说话人元数据及观测用的 8 bytes 支持。因果资格范围从合法话语特征就绪至 logits。

## 入口和实现接口

| R04 调用位置 | 复用的实际定义和合同 |
| --- | --- |
| `model.py` 的 `R04.forward` | `DeepIntegrated003.__init__(PRODUCT, deploy=...)`、`ResidualEncoder.forward(values, visible)` 和 `interaction_pairs(factors, availability, additive=False)`；`TrackCore.forward(h0, adjacency, relations, attention_mask)` 四次原读出；继承 `CandidateOutput` 的原模型字段 |
| `online.py` 的 `R04Online` | `PTrack._batch(inputs, observe)` 返回有效掩码、首说话人、槽张量及可见性；`PTrack._state` 核对原 C0–C3 状态和旧说话人；`TrackDeployment._current(model, features, valid, visible)` 返回 h0；按 `strict_scan` 四层原公式读取未归一化前缀；`readout(layer, tracks, first)` 按 same/other 读出 |
| `runtime.py` 的 `Runtime` | `CandidateRuntime` 构造原 RNG、采样、AdamW 配置和评估；`objectives(output, labels, main_ce)` 返回原 L0 与支持；`observe_dropout(layer)` 接收一次 `[B,L,300]` 调用；`TrainDevRuntime.save_epoch(directory, epoch=..., dev=...)` 使用原原子快照、选择器和恢复 |
| `run_merc_v2_r04.py` 的 `Batch` | 直接复用 R03 的批次状态、锁、回执、入口参数和授权链；正式结构调用原 `load_reference`、静态 `structure(projection_dir, reference)`、原 V100 `formal_environment(historical)`；`train_arm(runtime, run, epochs=..., resume=..., stop_after=...)` 处理原子训练 |
| `v2_r04_analysis.py` | 原 `trajectory`、`collect_endpoint`、`paired_tables`、对话 bootstrap 及 `pack_verified` 提供训练复算、端点指标和发布。R04 仅产出一组 FULL，正式比较从已认证历史 V1 读取 FULL |

指标导出覆盖同一 Best 的 ACC、W-F1、Macro-F1、UAR、NLL、Brier、ECE 及 Best/E30 完整预测。还包含六类、15 个类别对、误判到上一同人真类、当前真类相对上一同人真类及最强错误类边际、配对修复/损害、预测一致、SHIFT/STABLE/NO_HISTORY、同人/他人支持、说话人切换和配对对话 Bootstrap。标签分组仅在分析期使用。训练逐次记录原 L0、随机流、五矩阵权重/梯度范数、裁剪前后值、投影分布和饱和率、两路响应和注入范数、注入相对 B 幅度、方向余弦、抵消及零支持证据。幅度比分母安全常数为 1e-12，近零人数单列。统计在无梯度路径计算。

## Protocol A 签发边界

seed100；Train 100 对话/4830 条，Dev 20 对话/980 条；30 轮 210 次成功更新。原采样带及 Train/Dev-only 投影。FP32 AdamW lr 5e-4，betas (0.9, 0.999)，eps 1e-6，weight_decay 0，foreach False，clip 5，CL_OFF，无 scheduler。Best 按未舍入 Dev W-F1 最大、原硬标签 CE 最小、最早 epoch 依次选择。V1 E11 ACC 0.7091836734693877，W-F1 0.7059162689688828，695/980。GO 要求两项至少 +0.5 pp 且至少 700 正确。STRONG_GO 要求 ACC 至少 +1.0 pp、W-F1 至少 +0.5 pp，且至少 705 正确。沿用原 REVIEW、STOP 与 INVALID。协议 B 保留诊断用途。

结构预检只读取既有 Train/Dev 元数据和原投影字节散列，GPU 预检调用隔离的合成参考、梯度、原首批 Dropout 形状/随机流及资源测试。执行远端预检、正式训练、真实推理、追加对照、多 seed 与 Test 的本轮计数均为 0。五项 Test 计数均为零。未来固定权重双路介入关闭同人时须重算 $q_O$ 中的嵌套项。即使总体 GO，SHIFT 缺少改善仍应收窄机制主张。
