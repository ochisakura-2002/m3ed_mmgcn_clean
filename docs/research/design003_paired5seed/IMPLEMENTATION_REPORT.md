# DESIGN_003 五种子确认实施报告

任务 MERC_DESIGN_003_PAIRED_MULTISEED_CONFIRMATION_001，工作流 MULTIDAG。冻结基线为 `0e96f1a6de779d64d8fb432c2127af6e79fe2fe2`。新实验使用 `deep_integrated_003_paired_recipe_v1`、独立 checkpoint schema 和批次 `design003_paired5seed_20261130_01`。seed100 的 N0/P 两臂来自正式归档。42、2024、2026、3407 各执行 N0/P，共 8 组、1680 次正式更新。Windows 只用合成 Train/Dev，Test HOLD。

## 科研合同

继承原 1024/1582/342 输入、T160/A96/V64 残差编码、64D 因子及原加性和乘积交互。图前顺序 A/V/T/q，总宽 384。四层 TrackCore，1920→300→300→6 原主头，原 .4 Dropout。联合目标为主硬 CE + .1 文本 CE + .1 音视频 CE。复用冻结 forward、读出、目标及梯度路由。两臂训练参数均为 2,326,402，部署参数均为 2,325,238。部署状态带 seed，严格加载后核对主路 logits。

Protocol A 的 Train 为 100 段/4,830 话语，Dev 为 20 段/980 话语。30 轮、每轮 7 步，B16 和末批 4，FP32、CL_OFF、AdamW lr 5e-4、betas (.9,.999)、eps 1e-6、wd 0、foreach=False、clip 5，无 scheduler。Best 依次取 Dev W-F1 最大、主 CE 最小、最早轮。E1 `train_arm` 以完整 epoch 为提交边界，从磁盘严格重载 Best 和 E30。进程中断时从最近完整轮的模型、优化器和 RNG 恢复。

初始化私有 CPU 流为 s、s×100000+301、s×100000+303，对应 shared、Track、分类器尾部。seed100 与原值相同。训练 RNG、实际 AuditRuntime loader 和固定权重 Fit generator 用 s。诊断以 s×100000+307 隔离 Torch 随机流。原固定诊断对话保持相同。新构造和部署在实验 runtime 命名空间内，保留既有 F0 模型范围和历史隔离白名单。训练和部署的 seed 键用于拒绝跨种子恢复或加载。

## 执行与资源

| 命令 | 行为 |
| --- | --- |
| `plan` | 读取严格 YAML，展开预算、双臂和正式 8 个作业 |
| `history` | 只读认证真包，可补充逐 seed 的原 Best 权重路径 |
| `smoke` | 五 seed 双臂 CPU 合成闭环，可注入 epoch 中断或延迟分析 |
| `preflight` | 真投影及历史认证、HEAD、Ubuntu 环境、八臂合成因果和配对、逐 seed 采样 |
| `run` | 校验审核过的预检 SHA、源码与环境，串行写原批次 |
| `status` | 批次和 seed/arm 原子状态及已落盘的 epoch 进度 |
| `resume-training` | 核验同批次与已完成产物，续训剩余臂或未完成 epoch |
| `resume-analysis` | 恢复验证、分析和归档 |
| `collect` / `verify` | 校验归档和原批次，支持由结构化表重绘 |

`profile_shape` 在代表 seed 的两臂测试保守全批、代表全批和保守末批。其他 seed 的计算形状、参数及 dtype 相同。回执记录 FP32 合成前后向和推理，实测峰值与 AdamW 显存估算分列。正式每轮另记录更新、Fit/Dev、机制诊断耗时和峰值。V100 资源结论待真实预检。

## 归档与裁决

固定 Dev 的种子区间取 seed 为单位。固定 seed 的对话区间以 Dev 整段对话为簇，同一重采样用于模型和种子。Train 与 Dev 有 Ses04 演员重叠，固定 Dev 已反复用于开发。机制结果限固定诊断对话。

晋级规则采用未舍入分类指标。P−F0 需五个合法同 seed F0，平均 W-F1 ≥0.50 pp、平均 ACC ≥0、至少四个 W-F1 严格胜出。P−N0 平均 W-F1 ≥0.25 pp。Best 决定门槛。E30、后十轮、Fit−Dev 和 q 增长用于诊断。B0 seed100 仅为描述记录。

| 文件或表 | 主键与内容 |
| --- | --- |
| `analysis_protocol.json`、`batch_state.json`、`run_identity.json`、`sampler_tapes.json` | 配方、Dev 人口、HOLD、初始化、采样、源码和 checkpoint |
| `seed_endpoints`、`seed_summary`、`paired_seed_deltas`、`paired_seed_summary` | seed、arm、endpoint，Best/E30/E21–30、均值、样本 SD、pp、胜平负、配对 t 区间、精确符号翻转 |
| `trajectory`、`fit_dev_gap`、`tail_metrics`、`training_objective`、`optimizer_steps` | seed、arm、epoch 或 population，在线损失、固定权重 Fit 指标、更新步、实际分母 |
| `predictions`、`overall_metrics`、`confusion`、`per_class`、`reliability` | seed、arm、endpoint，话语 ID、说话人、位置、logits、概率、CE、NLL、Brier、ECE |
| `utterance_pair`、`subgroups`、`r_d_net`、`confusion_migrations`、`paired_bootstrap` | seed、arm、control、endpoint 加话语、类别或分组，含 SHIFT/STABLE/NO_HISTORY 与配对变化 |
| `mechanism`、`gradient_routing`、`diagnostic_losses`、`diagnostic_samples`、`scale_growth`、`paired_q_growth` | 固定诊断对话 E0 至末轮的 p/e/TA/TV/q、Track 分块、梯度范数与余弦 |
| `epoch_resources`、`resource_identity`、`checkpoint_identity` | seed、arm、epoch 或 checkpoint，耗时、峰值、参数、步数、SHA |
| `history_status`、`f0_identity.json`、`f0_reference_*`、`b0_descriptive` | 历史身份与证据等级，F0 Best 预测与 Dev 轨迹 |

seed100 正式包以外层 SHA、原 manifest、原预检、源码 129 项清单、端点及配对证据认证复用。Fusion 全链路包的 SHA 与 Fusion 阶段项目源匹配。五个 F0 的原始 Best 预测及 30 轮轨迹可复算，均有同 seed 的 sampler 哈希。seed100 经原 F0/D0 权重桥接认证。42、2024、2026、3407 本地缺 Best checkpoint 字节，列为 `REFERENCE_ONLY`。正式预检按同 seed 检查实际历史 Best 和新 loader。五 seed F0 晋级条件保留待定状态。

本地旧实施 ZIP 的 SHA 为 `1314c3b58bf0ab61b737ad11915e9bc79ec0fb9038769e6c61339a428afc81b2`，合同登记值为 `a78862db0839e6427308aa27c395a538a5658537a56ec295dc6d21e66d063eaf`。旧 ZIP 用作旁证，正式身份使用批准 HEAD、正式回传包和预检签名。已定位的本地资料未发现单独的 `20261129项目源.md` 和 `实验回传规范.md`，本次归档验收使用长期工作规范第 9 节与正式 DESIGN_003 归档 schema。
