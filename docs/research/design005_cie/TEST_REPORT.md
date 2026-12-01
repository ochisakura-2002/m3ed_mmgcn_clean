# DESIGN_005 CIE 本地验收

Windows `m3ed_mmgcn` 环境，Python 3.9.25、Torch 2.6.0+cpu、FP32。CIE 核心测试设为单线程。模型与运行源固定后回归 64 通过、1 跳过。跳过项依赖真实 DESIGN_003 历史包。14 条 warning 来自现有 Matplotlib/Pyparsing 弃用提示。

```powershell
conda run -n m3ed_mmgcn python -B -m pytest -p no:cacheprovider -q -r a --capture=tee-sys tests/models/multidag_cl/design005_cie tests/models/multidag_cl/deep_integrated_003 tests/models/multidag_cl/deep_integrated_003_multiseed tests/models/multidag_cl/design003_p2
```

执行时直接调用同一 Conda 环境的 Python。完整输出见审核包 `evidence/pytest.log`。

## 数值验证

| 路径 | 实测 |
|---|---|
| 独立密集 pair oracle，L=1 | forward 和梯度最大绝对差均为 0 |
| 独立密集 pair oracle，L=7 | forward 2.09e-7，梯度 2.86e-6 |
| 独立密集 pair oracle，L=128 | forward 1.79e-7，梯度 6.20e-6 |
| 两级逐轮缓存，L=128，三种有效长度 | S₂ 最大绝对差 3.87e-7 |
| E0 原 P 对 CIE，合成首批 | 共享权重、logits、L0 和共享梯度实测差均为 0。两模型都仅调用一次 300D dropout，RNG 前后及可见位掩码签名一致 |
| 零开与后续学习 | 首批投影梯度范数约 0.03246，上游新增参数梯度为零。激活分类投影后，代表性样本中所有新增张量的主 CE 梯度有限且非零 |
| 已激活 CIE 的完整 logits | 前缀裁剪最大绝对差 2.98e-8，同形未来扰动差为 0。训练模型 eval 与严格部署 logits 差为 0 |

## EXECUTION_PATH_COVERAGE

| 路径 | 真实函数和输入 | 结果 |
|---|---|---|
| CLI 和配方 | `main/parse/recipe/source_identity`，本地真实 checkout | PASS。plan、help、源清单、非法模式、缺参、正式入口身份拒绝 |
| 冻结源码与历史资产 | `history_check/read_paired/verify_frozen_source`，真实 Git、Fusion 字节、独立历史 schema fixture | Fusion SHA 匹配。缺资产、错误 SHA、fixture gzip 成员 schema 拒绝通过。完整真实 P 双归档和 F0 成员认证 REMOTE_REQUIRED |
| 递推、键值读取及梯度 | `HistoryEvidence/strict_history`，mask 和因子真实 autograd | PASS。直接密集公式及流式参考按 FP32 容差通过 |
| 模型因果及掩码 | `CIEModel.forward`，合成变长对话，非零 CIE 路径 | PASS。说话人重编号、单人、对话隔离、未来特征/说话人/可用性扰动、缺失、合法零、padding、首轮、非法 prefix 和第三组 |
| 初始化、损失和导出 | `build_model/pair_first_update/objectives/deployment` | PASS。P 直接模式、初始化随机流、L0 空支持与独立分母、严格 checkpoint、训练/部署参数数目与 E0 配对 |
| 训练与评价 | `Runtime.train_step/train_arm/ValidationCheckpointSelector`，合成 Train 20 话语、Dev 5 话语 | PASS。真实 AdamW、梯度裁剪入口、每轮固定权重 Fit/Dev、checkpoint Best 复算。注入错误 RNG 后更新数和权重保持原状态 |
| 续训与并发门禁 | `batch_lock/execute/train_arm/Runtime.validate_checkpoint`，合成 E1 断点 | PASS。与连续运行逐值一致的模型、优化器、RNG、selector、tape 及 Best/E30 报告。重复启动、正在持锁、跨批 checkpoint 和被改回执均被拒绝 |
| 分析与复读 | `export/verify/collect`，实际训练结果、分析中断注入 | PASS。断点续训完成后独立恢复分析，训练结果哈希一致。复读端点预测、选择、采样及文件 SHA；逐张重绘 6 PNG 与 6 SVG、篡改成员拒绝 |
| 正式历史资产、CUDA E0、设备现状与 V100 性能 | `history_check/load_inputs/formal_environment/measure_resources` | REMOTE_REQUIRED。需要真实归档、授权投影、获批提交、V100 及历史环境 |
| 正式 210 更新与真实回传 | `train_arm/execute/export` | NOT_RUN。待真实预检审核及正式训练授权。Test HOLD |

## 回归与演练证据

首次完整回归发现 CIE 模型放在历史 F0 源码守卫的范围内，独立历史 fixture 在读到 gzip manifest 前被拒绝。将模型迁入 P2 采用的 `models/experimental/` 后，原守卫运行通过，按预期读到 fixture manifest 再依据 schema 拒绝。当时的真实失败日志和最终日志均附在审核包。

显式 CLI 演练批次 `cie_review_final` 先运行一轮，再续训到第二轮并注入分析失败。随后独立执行 `resume-analysis`、`status`、`collect` 和 `verify --redraw-dir`。合成归档范围和身份见 `evidence/synthetic/` 与 `evidence/verify.json`。正式更新、远端实测和 Test 计数保持为 0。
