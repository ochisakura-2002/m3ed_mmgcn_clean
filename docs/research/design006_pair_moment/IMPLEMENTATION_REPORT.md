# DESIGN_006 PM-TRE 本地实施报告

TASK_ID 为 MERC_DESIGN_006_PAIR_MOMENT_IMPLEMENTATION_001。实施依据为 2026-12-01 新版合同。工作区在 MULTIDAG 分支 `feat/multidag-cl-paper-reimplementation`，实际 HEAD 为 `55474c661ffea83a4547b204e56334fcdbe39170`。guard 通过，暂存区为空。候选增量使用独立路径。审查包保留任务开始和结束的 Git 状态、工作区 diff stat 及新增文件的 no-index diff。

## 实现

- 三路 P ResidualEncoder 逐话语取私有向量和 64D 因子。TA/TV 使用同一文本因子和各自另一端点。709D 载荷按 A、V、T、TA、TV 写入说话人来源槽。配对共享交集可用位和正质量分母，格内读取端点均值、带符号协方差和当前中心积超额。
- Track 扫描以 exclusive cumsum 直接构造严格项。有效全缺失仍推进时轴，padding 不写入。一次向量化投影八格，same、other 各按 1–4 层排列。453D 当前证据和八个 128D 格组成 1477D，接 768、512、6 分类器。每次训练主前向调用一次 512D inverted Dropout。旧 P 的合并层和分类主路未被挂到候选模型。
- 生产批量使用线性时轴扫描，未构造 L×L 邻接或关系矩阵。逐步接口用同一套证据投影和分类权重，每对话缓存 5,672 个 FP32 数值，即 22,688 B，加说话人和步数。部署模型移除两 L0 head。
- 同环境复用 P 三 encoder 和两 L0 head 的初值。新仿射用隔离 CPU RNG seed10000601 按合同顺序构造。复用原 AdamW、L0、Train/Dev sampler、硬 CE 和 Dev selector。旧 P 的完整历史初值、采样与预检使用原认证。候选自己的首步和恢复 RNG 单独认证。
- 实测训练 2,128,130 参数，部署 2,126,966 参数。公式估算每有效话语约 3.002M 个稠密仿射 MAC，扫描随序列长度线性增长。正式预检会测量实际典型批和上界、PM/P/P-Original 的整段 P50/P95、峰值 allocated/reserved 和吞吐，以及 PM 的缓存单步时间。

## 本地验收

Windows 环境为 Python 3.9.25、Torch 2.6.0+cpu。pytest 为 5 passed，14 条已存在的 Matplotlib/Pyparsing 弃用告警。测试覆盖 L128/93/11 混合缺失的 FP64 严格传播参考、梯度、padding、单/双说话人、第三人拒绝、活跃历史下未来扰动和已更新参数下的严格因果。对共同支持的 FP64 直接加权中心积，生产 FP32 协方差最大绝对差为 4.38196074e-7，当前超额为 1.16784943e-6。L128 两会话交错逐步 logits 与 batch 最大绝对差为 1.04308128e-7。

同环境 P 共有张量逐值一致。Windows 上重建 P 全参数 SHA 为 `757260cd290976fc0195252a2098a51ff8a3f2ccb85ef837ac9294725ad7bc26`，与批准历史 Ubuntu SHA 不同，原因仍未分离。PM 本地全参数 SHA 为 `d98c0628c3e0714f41b14323fafcb9c23703591c9393ff88b915ec912f98a4d6`，PM 共有子集 SHA 为 `be431f4171349a8dbe2813a0a57ad52567a18e83c1018caab4aeb21a6054fee7`。正式预检保留 P 完整历史初始化与 PM 共有子集门禁。

合成两 epoch 实际运行了 Trainer→Best 选择→预测回传→归档复核，并在 E1 暂停、恢复至 E2 后与连续训练逐值比对。另演练了训练完成后发布中断，只恢复分析。错误身份、重复启动、批锁、回执篡改和坏归档均被拒绝。合成归档和 CLI 实测见包内 `review_evidence/`。合成指标仅用于工程验证。

## 待审范围与风险

| 项目 | 已有证据与接下来核验 |
|---|---|
| 真实身份（C14） | Fusion 外层 SHA256 本地匹配。两份 P 归档本地缺失。使用真实解析器拒绝同 schema 的损坏 fixture，使用合成 P/F0 端点验证缺失历史记录及配对比较。真实证书、投影、历史 P 全参和采样带配对需获批后验证。 |
| 资源和可见性（C10、C13） | 仅提供特征到 logits 的因果证据。V100、端到端上游到达、部署延迟和内存峰值未实测。 |
| 表征和训练（C01–C03、C05–C08、C11–C12） | 现有代码能量测 E0/Best/E30 的配对因子、乘积、支持质量和格内尺度与梯度。是否有效、稀疏共观测是否成为瓶颈、四层是否冗余，等实际回传后结合效果和资源判断。 |
| 转折和泛化（C04、C09） | 回传含固定 SHIFT/STABLE/NO_HISTORY 组。正式 Dev 单种子仅用于首筛，若正向，再独立审核 Train-only 分组 OOF 和五 seed。当前五 seed 约 72% 属研发目标。 |

本轮仅实现 PM seed100 的 30 epoch、210 次正式更新计划。正式更新实际为 0，全部 Test 计数为 0。真实预检、正式训练和 Test 各自等待后续授权。操作命令见 [RUNBOOK.md](RUNBOOK.md)。
