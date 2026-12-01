# P2 R2 本地验收

环境为 Windows `m3ed_mmgcn`，Python 3.9.25、Torch 2.6.0+cpu。运行器固定 CPU 单线程。所有训练样本是程序生成的 Train/Dev 合成对话。

| 执行路径 | 实际入口 | 结果 |
|---|---|---|
| 新模型与冻结模型回归 | `python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/design003_p2 tests/models/multidag_cl/deep_integrated_003/test_model.py` | 37 passed，其中新增 21 项 |
| G0L0 退化 | `preflight.regression` | 对冻结 P 的初始化、主路、目标、梯度、Dropout RNG 和部署逐值一致 |
| 有界数值和数学等价 | Torch FP64 gradcheck、解析与单侧差分、FP32 backward | 零值、`1e-40/1e-30/1e30/3e38`、混合幅度、δ/K 两侧和 q cap 检查通过 |
| L1 路由与空集合 | 同参数 P2/P2-Add 实际模型 | logits、分母、loss 和逐参数辅助梯度逐值一致。缺失监督为精确零；合法零输入仍可产生非零因子 |
| 因果和部署 | 五臂 CLI 合成预检 | 前缀和未来扰动、说话人重编号、对话隔离、padding、缺失及部署等价通过 |
| 连续训练、续训 | `exercise_cli` 真实子进程 | 五臂各 2 epoch/2 updates。续训对连续训练的模型、优化器、RNG、选择器、采样和两个端点逐值一致 |
| 进程锁 | 独立锁持有进程竞争真实 `resume-training` | 冲突进程非零退出，原批次随后正常恢复 |
| 归档恢复与重画 | `resume-analysis` → `collect` → `verify --redraw-dir` | 人工分析中断退出非零。恢复后五臂结果 SHA 保持一致。预测复算和重画通过 |
| 重复启动 | 已发布批次再次运行 `smoke` | 非零退出，发布状态保留 |
| 接口与依赖 | 编译新源码、枚举仓库导入真实符号及签名、隔离树 CLI | 从冻结基准依赖、登记源码七项拼装的隔离树完成独立五臂一轮 smoke |
| 保护边界负测 | 隔离树实际旧 F0 verifier 和新候选入口 | TrackCore 篡改、旧保护树未登记文件、新候选树未登记文件均拒绝 |
| 历史桥接 | 本地真实五种子包和 Fusion 包 | 验证 seed100 P/N0 tape、P 的 210 条更新 RNG、固定 39 话语 ID、Dev 标记和 F0 Best；缺件和坏外层 SHA 被拒绝 |
| CUDA 真实预检与原 seed100/E1 包认证 | Ubuntu 授权后运行 `preflight` | 待验证。Windows 初值摘要与历史 Linux 摘要不同 |

因果比较容差为 FP32 `atol=2e-6`、`rtol=2e-5`，同形状 speaker 重编号、对话隔离和部署使用零容差。FP32 有界 RMS 和 W Frobenius 验收留 `2e-6` 误差。归一化 primitive 的 FP64 公式比对使用 `5e-15`，边界采用解析单侧差分。拟合稳定性和概率质量仍需正式数据结果。

合成 E0 的加法/乘积 RMS 比分别为 TA 1.047711、TV 0.929481、pre-cap q 0.994955、post-cap q 0.995024。四值都在登记的 [0.8, 1.2] 内。正式 E0 将在同一实际 Fit batch 上重新登记。

审核 ZIP 收录执行日志、依赖与接口清单、历史回执、分析归档及校验清单。静态检查覆盖源码可编译性和真实导入，动态验证覆盖上述本地路径。运行日志中的合成短程末轮字段沿用正式接口的 E30 键，实际 epoch 由 `endpoint_epoch` 和分析协议明确记录。
