# 本地测试报告

| 验收 | 实测 |
| --- | --- |
| 环境 | Windows，已安装 `m3ed_mmgcn`，Python 3.9.25，Torch 2.6.0+cpu |
| 语法、配置与入口 | `py_compile`、实际 import、`--help`、`plan` 均通过，配置锁定原 210 步 |
| 新候选专项 | `python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/v2_r02_cs` 通过 20 项 |
| 冻结模型回归 | `pytest --import-mode=importlib` 同轮执行 `deep_integrated_003/test_model.py` 与 `v2_r01_r/test_model.py`，24 项通过 |
| 候选快照 | Git HEAD 归档加本轮代码/配置/测试覆盖层。真实 `--help`、`plan`、单轮 CLI smoke 和专项测试通过 |
| 实际训练和恢复 | `cpu_final_cont` 连续 2 步，`cpu_final_resume` 在 E1 完整落盘后经独立进程恢复 E2。双方模型、优化器、RNG 和轨迹逐值一致。两轮 Dev W-F1 均为 0.2，E2 按较低硬 CE 选为 Best。`cpu_final_off` 另完成 OFF CLI 单步与归档验证 |
| 首仿射数学 | FP32 绝对误差最大 `4.842877388e−08`，阈值 `atol=1e−6, rtol=1e−5`，ReLU 反例通过 |
| 部署 | 原 CHAIN04 合成 Dense/Scan/Step 与未来扰动、前缀、互相隔离的 Step 流检查通过 |
| 故障分支 | manifest 非法 split、配对坏输入、支持不足、覆盖回执篡改、重复 ID、缺正式授权和分析恢复均核验 |
| 历史与真实数据 | 本地 V1 原档不可用，历史 R01-R 采样带认证与指标人口聚合核验通过。真实配对、GPU 和正式比较均待补证 |

首次数学回归中，测试把带梯度参数直接传给要求 CPU detached tensor 的状态摘要函数。修正测试输入后冻结更新对比通过。首次候选快照的故障注入用例在 Windows checkpoint 临时路径过长处失败，缩短测试批次名和目标根路径后通过。冻结回归合并运行时因同名 `test_model.py` 冲突，改用 `--import-mode=importlib` 后通过。Matplotlib 依赖报出 14 条 Pyparsing deprecation warnings，图表和回读均成功。没有装依赖。

`evidence/SYNTHETIC_RESUME_COMPARISON.json` 保存实际训练与恢复逐项断言、两次更新的真实合成分项和候选轨迹。两个归档都通过 `verify`。同一 Best 在合成 Dev 五条话语上的 ACC/W-F1 均为 0.2，仅用于验收读取路径。`evidence/HISTORICAL_TAPE_AUDIT.json` 为旧归档静态统计。 `evidence/SNAPSHOT_TESTS.txt` 和 `evidence/CANDIDATE_SNAPSHOT.json` 提供独立候选树回执。
