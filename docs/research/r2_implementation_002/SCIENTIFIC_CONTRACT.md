# V2-R02-CS 科学合同

唯一候选是 Cross-session Joint Evidence Interpolation。首筛比较 DESIGN_003 P-Track + L0 在同一 Protocol A 数据、初始化、采样次序和主 Dropout 流下，加入跨 Session 同类监督后是否改善真实分类。V1 seed100 比较来自两份认证历史归档各自记录的同一 Best。认证逻辑要求 980 条 Dev、E11 和 695 条正确，并从未舍入历史指标计算差值。

- 冻结模型输入 A1582、V342、T1024，私有宽度 96/64/160，三路 64 维因子，TA/TV 乘积，384 维当前证据，双来源四层 TrackCore，原关系读出和 1920→300→300→6 分类器。部署直接继承原参数 schema 与原因果路径。
- 每个 Train 批先按原对话和话语位置展平，再按六类 `hap,sad,neu,ang,exc,fru` 和认证 Session 分桶。每类最多构造 `min(N, 2(N−m))` 条有向边，每个保留端点入度和出度均为 1。两端保留各自已有的合法历史。
- 只插值首仿射输出。在两端间按由三个独立均匀样本中值给出的 Beta(2,2) 权重混合。共享分类尾部，辅助倒置 Dropout 为 0.4，梯度进入两端、共享分类器和骨干。两原辅助头继续从各自的 L0 损失接收直接梯度。
- `J = L_main + 0.1 L_T + 0.1 L_AV + 0.2 L_CS`。`L_CS` 用本批全部真实有效主标签话语作分母。零配对的新增损失为图连通的有限零，实际反传保留原 V1 图的梯度累加顺序。无有效主标签仍由原合同拒绝。新权重从第 1 到第 210 次更新固定为 0.2。
- 配对 CPU、λ CPU、辅助设备 Dropout 各自使用 10000201、10000202、10000203。零配对不推进三流。checkpoint 保留三流、主流、模型、优化器、选择器、游标和每批配对轨迹 SHA。OFF 不捕获首仿射且不创建这三条流。
- 正式预算 seed100、30 epoch、每轮 6×16＋4 段，合计 210 次成功更新。AdamW `lr=5e-4, betas=(0.9,0.999), eps=1e-6, weight_decay=0, foreach=False`，全参数 clip=5，FP32，CL_OFF，Scheduler_OFF。

Best 按未舍入 Dev W-F1 最高、硬标签 CE 最低、最早 epoch 排序。首筛 `STRONG_GO` 为 ACC ≥ +1.0 pp 且 W-F1 ≥ +0.5 pp，`GO` 为两项至少 +0.5 pp，`REVIEW` 为两项为正但至少一项不足 +0.5 pp，或一项至少 +0.5 pp 且另一项持平。其余有效结果为 `STOP`。关键科学或工程身份失败先保留证据，正式结果判为 `INVALID`。合成结果使用 `NOT_EVALUATED`。

Protocol B 延期，Test HOLD。候选的实测分类结论、真实部署认证和正式运行权限待后续独立审批。 [实施报告](IMPLEMENTATION_REPORT.md)
