# 关键执行路径覆盖

| 执行路径 | 真实接口和输入 | 本地验收与待补证 |
|---|---|---|
| 配置与入口 | 模块 CLI `--help`、`plan`、`load_recipe` | 实际 CLI 成功，错误 batch size 被拒绝 |
| 候选模型 | 原邻接及 speaker relation、TrackCore384、四层 MultiDAGLayer384 | 参数、维度、前缀、未来扰动、说话人重编号、对话隔离、零值和缺失通过 |
| 冻结模型 | `paired_model → FusionTAV`，W100 fixture | 同权重同 RNG 时五个状态、logits、prob、训练 Dropout 后 RNG 逐值一致 |
| 损失和优化 | `AuditRuntime.forward_batch → objectives → AdamW/clip` | 真 autograd 路由与分母通过，四臂实际 CPU 更新和 Dropout 调用均已记录 |
| 训练采样和指标 | 原 CL_OFF loader、collate、FitView、Dev evaluator 和 selector | CPU 实走。独立检查预测、NLL、Brier、ECE、混淆、Best/E30。真实 100/20 对话及 30 轮采样带待认证 |
| 断点、锁与重复启动 | E1 `train_arm`、TrainDevRuntime `resume`、原批次锁 | E01 终止、实际 CLI 恢复并对照连续训练。竞争锁及重复 ID 拒绝 |
| 发布中断 | `publish`、`resume-analysis`、`collect`、`verify`、`replot` | 注入目标目录冲突，保留四臂 COMPLETE。解除试验夹具冲突后归档、逐话语验证和独立重绘均通过，checkpoint SHA 保持一致 |
| G4 源码兼容 | 新版策略比对审计提交的 blob 与实际源码 | 73 个受保护源码及两个明确新增路径通过，快照修改旧 Track 字节或加入未登记同级文件均被拒绝 |
| E1 历史 | 真实 E1 `verify_bundle` 和 B0 配方／选点检查 | 正式归档和 132 个历史源码 SHA 复核，B0 E13 与 E30 通过 |
| D0 历史 | 正式 D Stage B 通过原 `read_history_archive`，真实 Stage A 摘要、D0 TSV/Best、E1 Dev 人口 | 实物归档端点和 30 轮轨迹通过。PIL fixture 异常矩阵运行。真实 projection 与 F0/D0 权重加载及历史 CUDA 环境留待远端 |
| V100 资源 | 认证后合成的四个真实尺寸形状、forward/backward/推理及显存 | REMOTE_REQUIRED，零正式更新。P-Original 未判资源或科研结果 |
| 候选树 | Git HEAD 归档加显式 candidate overlay，引用同一只读 Git 元数据 | 在隔离树实跑 CPU CLI 和测试，依赖闭包复算 |

在未叠加候选文件的 HEAD 隔离树上复现了旧 PIL 的 G4 guard 失败。旧 PIL guard 与 G4 比较时包含后来纳入 HEAD 的两个 E1 模型文件。DESIGN_003 使用自身的真实兼容路径，历史 guard 文件保留原样。
