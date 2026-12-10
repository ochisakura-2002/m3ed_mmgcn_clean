# 实施与证据

## 实际入口和复用合同

| 新调用位置 | 冻结入口或类型 | 输入及输出 |
| --- | --- | --- |
| protocol.real_population | group_isolated.protocol.read_frozen(root)、population(dataset)、describe(rows) | 读取 G0 静态登记、重算 canonical 话语键、标签、角色、8 名演员与支持 |
| protocol.real_population | pairwise_preflight_inputs.load_projected_train_dev(directory, source, splits=SPLITS) | 先认证证书与固定文件名、哈希，再反序列化 Train/Dev-only PKL，返回 split dataset 和经验证证书 |
| training.tape | CurriculumRuntime.from_training_dataset、build_loader | 拟合人口映射到原 CL_OFF 7 bucket 难度排序与私有 epoch generator，取实际成批 dialogue/utterance ID。内容由投影 SHA 固定 |
| training.update | DeepIntegrated003(PRODUCT)、checked_input(batch, device)、masked_cross_entropy、objectives(output, labels, main_ce) | 冻结前向、有效位置硬标签 CE、原 L0 字典及分母。复用原 optimizer 超参与梯度裁剪 |
| diagnostics.split_history | TrackCore.readouts、CandidateOutput.layer_states/adjacency/mask/h_ta | 前缀累计和拆分各来源，原读出和分类计算用于各诊断。原 forward 提供 FULL 和原生模态掩码路径 |
| workflow.gpu_preflight | load_reference(paired_path, original_path)、formal_environment(reference.original) | 核对 V1 历史归档、本轮初始化和运行环境，无模型真实推理 |
| workflow.main / training.fit | batch_lock(path)、save_checkpoint_atomic(path,payload)、write_json_atomic(path,value) | 互斥批次写入、模型和优化器恢复、独立 checkpoint、预算及发布回执 |

Python 语法、实际导入、CLI、候选快照及合成执行核对接口真实性。动态消费者包括 CUDA 环境、真实持久化数据和 V100 数值，以远端预检补证。预算锁含 split、角色、实际源和配置 SHA、六轨迹及其 checkpoint SHA、十二个独立验证视图、全部未舍入候选指标、pooled 指标和四折选择结果。

训练 rolling recovery 含最近成功提交更新的模型、优化器、Python/NumPy/Torch CPU/CUDA RNG、轨迹、采样位置和已发布网格权重。只保留一份 rolling 最新状态和独立的网格/最终权重。若进程在更新和原子提交之间退出，尚未提交的试算更新须从旧状态重放。正式上限是成功持久化的逻辑优化器更新数；突然进程终止可增加少量物理重算。不同 fold 允许 Session 共享但角色 hash 不同。每个外折 checkpoint 绑定预算 SHA，所有 outer 完成后才评价任何一折。每折诊断有独立回执，四折合并分析目录和 ZIP 均先核验后原子发布。

## 输出对应

| 内容 | 文件 |
| --- | --- |
| 数据、身份、角色、采样 | protocol_manifest.json、source_identity.json、data_identity.json、population.csv、fold_roles.csv、role_manifests.json、sampler_manifest.json |
| 权限、预检、预算及进度 | split_preflight.json、gpu_preflight.json、test_access_counters.json、budget_lock.json、run_state.json |
| 内层训练及选择 | inner_trajectory.csv、inner_checkpoint_metrics.csv、inner_budget_selection.csv |
| 外层重拟合与自然 OOF | outer_fit_trajectory.csv、outer_checkpoint_manifest.json、outer_fold_metrics.csv、oof_predictions.csv、oof_metrics.json |
| 配对诊断 | intervention_predictions.csv、intervention_metrics.csv、intervention_repair_damage.csv、prediction_migrations.csv、class_metrics.csv、confusion_matrices.csv、class_pair_discrimination.csv、margin_statistics.csv |
| 分组、不确定性和耗时 | history_support.csv、shift_stable_analysis.csv、emotion_transitions.csv、session_heterogeneity.csv、bootstrap_summary.csv、resource_summary.json |
| 验证与绘图 | SHA256SUMS.txt、figure_index.json、内层 Accuracy/W-F1/NLL 及外层拟合 L0 的 PNG/SVG |

共享内层参考使用 G3 的分配与原采样器函数，V1 固定更新预算独立实现。预算锁、历史 checkpoint 和性能结果均由本轮 V1 在正式审批后产生。正式路径在原地认证 V1 的归档和投影，无新增资产下载、依赖安装或模型权重迁移。

## 权威输入与缺口

- 本轮任务书优先。MULTIDAG guard 验证的 HEAD 与起始 SHA 完全一致。
- 本地可读 V1 完整冻结手册与源码、R2-RESEARCH-001/002、R2-IMPLEMENTATION-001/002，R2-RESEARCH-002 的 07_PROTOCOL_B_RESEARCH_PLAN.md 已用于比对。以内层 Session 留一替代旧计划的 20% 对话建议。
- 本地可读 G0 冻结人口 JSON、G3 成对轨迹身份审计、历史源码和子任务报告。未找到精确命名的两个 20261125 合并项目源和完整第一阶段结项 ZIP。以直接冻结手册和实际源码补齐算法及接口；不从缺失材料推断实验观测。
- 本地缺原 Train/Dev-only 投影、V1 正式 original/paired5seed 原档、两份 R2 GPU 预检及正式 R01-R/R02-CS 训练归档。任务书中的候选结果仅作为任务背景；本报告未转录舍入数值为正式指标，也未复算对应结论。V1 归档及投影由远端预检补证，R01/R02 归档不参与预算或模型身份锁。

## 资源估算及边界

最多 900 内训与 600 外训更新，60 个内评分组合，28 个外层评价视图。每个外层批次执行一次 FULL 骨干，三种历史读出变化共享 FULL h0，另执行三次原生模态遮蔽骨干。FP32 模型训练张量约 8.9 MiB，30 份内层网格和四个外层权重约 302 MiB，10 份恢复状态及原子临时副本约 300 MiB，再计图表、回执及轻量归档。V100 最大静态长度 16 对话合成压力探针测到的峰值与真实运行耗时由后续报告补录。磁盘预检门限为 2 GiB。
