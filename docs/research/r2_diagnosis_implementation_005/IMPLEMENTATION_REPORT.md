# R2-DIAGNOSIS-IMPLEMENTATION-005 实施报告

工作流为 MULTIDAG。批准 base 为 `c35f900297272f739eed06b8c5e4e355c3545ae6`，只读 guard 通过。03–05 原文逐个核对了获批研究包的成员 SHA256。仓库新增文件由 Git 白名单列出，版本化入口位于 `scripts.diagnostics.experiments.merc_r2_diagnosis_005`。

| 环节 | 实际实现 |
| --- | --- |
| 资产 | 固定正式 Protocol B ZIP SHA256，再核对内部成员、归档选择锁、32 角色、采样带、四折 endpoint 和 complete 记录、初始化与内部步数。CPU strict load 后冻结参数。 |
| 人口 | 从认证 Train/Dev 投影只建立 Train view。按现有 `Population` 构造 ID、对话、Session、演员和标签顺序，并逐行绑定历史 FULL OOF。 |
| 私有读取 | 调用冻结 `ResidualEncoder` 并取第一个返回值，即第二个 LayerNorm 与 availability 清零之后的块。编码器自己的 factor 返回值丢弃。私有块导出一次后在本批内存复用。 |
| 拟合 | 当前折训练侧可见行拟合 FP64 均值和总体标准差，按块宽开方缩放，缺失块清零。六类无权重 L2 Logistic，六列权重且末类截距固定零。单 CPU 线程，冻结求解选项和收敛门槛。每轮封存未评分 logits 与求解记录后才评分。 |
| 诊断 | 从同一话语轴计算 raw/private/G、类对 AUROC 与二选一 ACC、各类支持、配对修复与损害。保留共同文本正确人口和 FULL→pTAV 四格，按固定 PCG64 对话分层抽样复算区间和裁决。 |
| 交付 | 正式归档经 SHA256 和 OOF 重算校验。求解错误保留阶段、调用数及求解记录。全部真实阶段待 GPT 审核后按授权运行。 |

工程约定包括使用独立 CPU 数据通路、实测记录 Logistic 权重范数供容量解释，以及在任一组缺少稳定正增量或 G 达正向门槛时触发固定敏感性。有效读出容量、上游特征独立性和新 Session 外推仍受原研究合同限制。

本地静态 `asset-check` 返回 HOLD，登记路径缺正式 Protocol B ZIP 和认证投影。四个真实外折的可用性及身份留待远端。真实预检、私有前向、Logistic 拟合、V1 更新和本轮 Test 的五项计数均为 0。
