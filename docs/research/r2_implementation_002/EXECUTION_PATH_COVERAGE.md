# 关键执行路径覆盖

| 执行路径 | 实际入口与依赖 | 本地证据 | 后续补证 |
| --- | --- | --- | --- |
| 配置与帮助 | `run_merc_v2_r02_cs.main/parse` → `spec.load_recipe` → 标准路径 resolver | CLI `--help`、`plan`、合成与正式审批参数拒绝。锁定 210 步 | 核对批准 HEAD 上的正式配置 |
| 旧历史 | `coverage.prior_train_evidence`，`v2_r01_r.reference.load_reference` | 正式 R01-R 原 ZIP 字节、回执、历史门禁摘要及 tape 已复核。两个原始 V1 归档在 Windows 缺失，CLI 走缺项分支 | 用户远端运行 `history-check` 并由 GPU 预检检查 tape 内容 |
| 数据身份 | `coverage.manifest_turns`、`read_real_inputs`；正式运行时 `original_dev_alignment.load_inputs` | 真实投影未读。合成元数据覆盖实际 actor、valid/padding、拒绝 Test 与 Dev 标签访问隔离。真实 sampler 中无模型计算 | 使用原投影通过三文件 SHA、人口和顺序检查 |
| 静态覆盖 | `coverage.replay` → `pairing.construct/replay_batch` | 81 个小桶独立最优匹配、真实结构的 210 批和 144,900 条合成曝光、PASS、BELOW_TARGET、坏 SHA 拒绝 | 使用认证 Train 标签运行并评估固定门槛 |
| 冻结模型与梯度 | `Runtime.train_step` → 原 `CandidateRuntime.forward_batch/objectives` → `capture_first_affine/cross_session_loss` | 主 logits、主 RNG、梯度连接、辅助头和 padding 验证；OFF、零配对更新与 V1 逐位一致。异常 hook 清理 | V100 合成等价、真实 A/B 更新前状态比对 |
| 训练及恢复 | `e1.runtime.train_arm` → `Runtime.save_epoch/checkpoint_payload/resume` → 原 AdamW、`ValidationCheckpointSelector` | 真实 CLI 连续和暂停/恢复各两步。完整模型、优化器、主/私有 RNG、游标、tape、Best、配对轨迹和端点逐值一致 | 正式时逐步检查历史主 RNG 和真实配对回执 |
| 选点与部署 | `deep_integrated_003.runtime.read_completed`，`DeepIntegrated003.deployment`，CHAIN04 `PTrack` | Best 按原规则重载，CPU 合成初始权重及本地训出 Best 的 Dense/Scan/Step 与前缀测试 | V100 合成预检，后续独立真实部署认证 |
| 发布与分析 | `v2_r02_cs_analysis.export/verify`，原 endpoint、softmax、硬 CE、报表和图表工具 | 合成归档回读、指标从预测复算、原 loss 及 CS 校验，分析故障注入后原结果 SHA 与优化步数保持 | 认证 V1 配对迁移、对话 bootstrap 和正式门限，保留 GPU 资源比较 |
| 状态与保护 | `batch/_coverage_receipt` → 原 `batch_lock` | 门槛未过和篡改回执拒绝，重复 ID 拒绝，`status`、`collect`、`resume-analysis` 实际调用 | 正式审批、远端批次互斥及资产同环境可用 |

静态统计权限约束无模型、无优化器。GPU 预检为合成前向和反向、零更新。合成路径的 `analysis_failed` 可重试，完成已有训练事务后进入独立分析恢复。
