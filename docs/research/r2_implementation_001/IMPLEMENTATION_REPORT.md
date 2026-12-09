# R2-IMPLEMENTATION-001 实施报告

**Windows 本地实现和合成验收通过。** 唯一候选 V2-R01-R，训练与部署均枚举为 **1,625,036** 参数。单对话固定状态的逻辑载荷 **74,168 B**。两轮 CPU 合成 CLI 实际训练、选点、末轮重载、部署状态导出与归档回读通过。输出保留 synthetic 标识，分类裁决 NOT_EVALUATED。

| 项目 | 交付 |
|---|---|
| 工作区 | MULTIDAG guard PASS，HEAD ecfb5016be989c577d4280a13721f52d73d5a678 |
| 工程结构 | 候选位于 `models/experimental/v2_r01_r/`，专用运行时和一条 CLI |
| 输入与学习 | 冻结原残差编码器复用。三路六类头、Helmert、三条件乘积、双源四带、共享判别、单优化器阶段损失 |
| 训练与发布 | 复用原采样、Fit/Dev、Best/E30、原子 checkpoint、严格恢复生命周期。分析导出逐轮/逐步、类别、预测、配对与资源数据 |
| 正式来源 | V1/F0 旧冻结源码门禁通过（73 件受保护文件）。新候选不写 V1 源码或规则。 |
| 未执行 | 真实 P 两归档验证、真实 980 条 Dev 配对、Ubuntu/V100、真实延迟、正式训练和真实数据推理 |

第一轮本地验收捕获了两处接口问题。环形计数移出需要先把布尔位转 int64，冻结哈希读取需要 detached CPU tensor。修改限于候选。早期放在 `models/multidag_cl/` 的路径移到实验命名空间，避免扩改冻结白名单。原 V1 路径、配方和已有 checkpoint schema 均按原入口执行。

最初把候选和所有旧套件装进同一 pytest 进程时，006/007 各自的运行时把对方的已导入模块计为自己的冻结依赖。用各自进程运行已通过。Windows 下 pytest 的私有临时目录创建导致访问拒绝，使用限定在本任务新临时目录的 mkdir 继承 ACL 方式复跑，保留正式路径本身。 [测试证据](TEST_REPORT.md)

## 本地待办状态

- **历史 ASSET_UNAVAILABLE。** 默认正式位置均无 `design003_seed100_20261130_01.tar.gz` 和 `design003_paired5seed_20261130_01.tar.gz`。本地正式对照尚未认证，没有重跑 V1。Windows CPU 的新旧模型共享随机张量已同环境逐张量验证，正式 Linux/CUDA 的原始摘要仍按历史回执核验。
- **远端预检待审批。** 需要用经确认的 HEAD、正式运行环境、两历史归档及认证 Train/Dev-only 投影。之后再判定采样、初始化、时间门槛和实机候选状态。
- **范围。** 只测试合成数据。MODEL_V1=FROZEN，PROTOCOL_B=DEFERRED，TEST=HOLD。正式训练步数、真实推理、Test 访问和 Git 写入均为 0。

全量 `git diff --stat` 仍只有原有九个 tracked 文件，375 additions、40 deletions。任务新增均未暂存。 [同步文件](REQUIRED_MODIFIED_FILES.md) · [工作树保护](UNRELATED_DIRTY_FILES.md) · [运行入口](RUNBOOK.md)
