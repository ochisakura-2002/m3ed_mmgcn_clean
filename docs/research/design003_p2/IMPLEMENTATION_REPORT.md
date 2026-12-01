# MERC DESIGN_003 P2 A1 R2 实施报告

任务 `MERC_DESIGN_003_P2_IMPLEMENTATION_001`，MULTIDAG，基准 `6d299065617a750e1b8042dcf61c0e6622989559`。执行合同为 2026-12-01 R2。本轮实施并验收 Windows CPU 合成路径，准备后续 V100 真实预检。正式更新、远端调用、Test 访问和 Git 写入均为 0。

## 工程实现

- A1 入口按 P2、G1L0、G0L1、RMS-only、P2-Add 固定顺序运行。配置登记 seed100、每臂 30 epochs × 7 updates，总计 1050 updates。采样、CL_OFF、hard CE、AdamW、clip 及 Best 选择复用冻结训练接口。CPU 合成批次采用合法合成 Train/Dev，独立写到 `tmp/design003_p2/`。
- 模型继承冻结 P 的构造器，使同环境下初始化和参数名称可逐值核对。模型身份隔离在 `models/experimental/multidag_cl_p2.py`，位于旧 F0 扫描边界之外。新入口登记七个运行源码路径并拒绝未登记的新增源码、缺文件或冻结依赖漂移。冻结 TrackCore、历史入口和已有脏文件保持原状。
- G1 的平滑 RMS 归一化、L1 的方向分母、W 封顶和 q cap 使用代数等价的缩放。计算 `Wbar` 时按缩放权重投影。极大有限值下，原实现的 `W * cap` 会在反向归约 `sum(grad * W)` 时溢出，改写后以 FP32 Torch 反向验证到 `3e38`。L1 硬边界和 W 边界在框架允许的有限单侧导数内。G0 主路保留原公式，未经封顶的乘积仍受 FP32 表示范围约束。
- G1L0 和 RMS-only 继续使用 L0。P2、G0L1、P2-Add 的 L1 方向乘积共享 W 参数。单独保留主路与方向辅助的 pair 诊断、逐因子径向和切向梯度，以及真正共享参数上的余弦。可用性使用显式 mask，空辅助监督返回精确零。部署使用独立 checkpoint schema，删除辅助头，禁用诊断，五臂训练和部署参数枚举分别为 2,326,402 与 2,325,238。
- 批次写入原子状态和进程锁。每次更新记录实际样本、目标数、Dropout 调用和 RNG。正式路径逐更新在 optimizer step 前检查历史 P 的 RNG 链。断点使用原子完整 epoch 快照恢复模型、优化器、RNG、Best 及 tape。分析失败后从既有训练提交重新生成轻量结果。
- 分析输出逐轮 Fit/Dev、实际训练目标、固定轮和 Tail、Best/E30 预测、逐类和混淆、SHIFT/STABLE/NO_HISTORY、修复/损坏和配对 bootstrap。记录机械诊断、全人口及固定对话分布、校准和错例置信。晋级硬线使用 R2 的未舍入 fraction，B0 比较保留描述性身份。归档独立复算预测指标并支持从表格重绘。

## 实际问题与后续验证

Windows `m3ed_mmgcn` 为 Python 3.9.25、Torch 2.6.0+cpu。首轮五臂训练完成后，Python 3.9 的 `Path.write_text` 拒绝 `newline` 参数，已改为直接写入 UTF-8 字节并复验归档。Windows pytest 临时目录遇 ACL 错误，测试改用工作区内的普通任务目录。

本地五臂与同环境冻结 P 的初始共享张量逐值一致。Windows 全量初值摘要为 `757260cd290976fc0195252a2098a51ff8a3f2ccb85ef837ac9294725ad7bc26`，历史 Linux/CUDA 证书为 `7c2bb07cebcc4e4425fabb83ad3921f8f863f1b75350cb2b218b66dec5a25c59`，共享和图分组摘要也有差异。当前证据只能建立同环境逐值等价，跨平台差异的具体算子尚未定位。真实预检须在历史 Ubuntu/Torch 环境核对初值、首个实际 Fit batch 和完整 RNG 链预期。如果仍不符，停止正式训练并同时保留冻结 P 与 P2 的同机回执供回审。

五种子归档和 Fusion 归档已在本地按实际结构验证 seed100 历史桥接。原 seed100 独立归档、E1 独立归档和远端投影尚未在本地验证。E1 缺失时可保留五种子归档中已登记的 B0 Best/E30 供描述性比较，B0 尾段状态标为缺失。F0 E30 使用已归档的 Dev 曲线，逐话语 E30 和 Fit 证据缺失。

V100 最重实际采样批次的 FP32 前后向、AdamW 峰值估计和部署 P/P2 的 B1 延迟与分配内存门禁尚需真实预检。源特征抽取的因果性不在 supplied-features→logits 验收范围内。正式科研裁决等待预算完整的五臂结果。
