# DESIGN_003 五种子本地验收

隔离树由冻结 HEAD 的 `git archive` 与本任务文件叠加。测试进程的 Git worktree 指向隔离树，使用原仓库的只读 Git 对象和索引。Python 3.9.25、Torch 2.6.0+cpu、SciPy 1.13.1、pytest 8.4.2，未安装依赖。

隔离 pytest 为 **73 passed、1 deselected、14 warnings**。完整命令和输出见审核 ZIP 的 `evidence/pytest.log`。排除的 E1 用例 `test_real_frozen_scope_and_preflight_synthetic_probe` 在叠加候选前的纯 HEAD 上也失败。该旧门禁把已经登记的 DESIGN_003 模型目录判为相对 G4 的变化。`evidence/pure_head_e1_scope.log` 和 `evidence/pure_head_e1_reason.txt` 保留证据。旧源码保持原样。其余警告来自 Matplotlib 使用旧 Pyparsing 接口。

| 入口与实测用例 | 执行证据与范围 |
| --- | --- |
| `plan`、`--help`、严格 YAML、Windows 正式预检拒绝 | `plan.log`、`help.log`、`frozen_and_new_yaml.log`、`formal_windows_blocked.log` |
| 全五 seed，N0/P 逐张量初值、首步 RNG、实际采样带、跨 seed 差异 | 定向测试及 CPU 入口合成预检，`smoke_interruption.log`、归档 `run_identity.json` 与 `sampler_tapes.json` |
| seed100 冻结模型等价 | 同初值、forward、loss、梯度、Dropout 后 RNG、loader、诊断、部署严格加载，CPU 逐值断言 |
| 4+2 长度序列与因果边界 | 实际候选前缀裁剪与未来扰动探针，已冻结 D003 的 mask、辅助梯度与读出回归一起执行 |
| `smoke`、`status`、`resume-training`、`collect` | 五 seed 双臂，共 20 次合成更新。首个臂在 E1 commit 后中断。定向测试比较两轮连续与续训的模型、优化器、RNG、selector、端点和 sampler |
| checkpoint、批次与锁拒绝 | 错 seed、错 tape、改动回执、争用批次锁、重复 smoke、已完成后再次恢复均有拒绝证据 |
| `resume-analysis` | 另一个五 seed 双臂夹具在训练后延迟分析。注入坏归档得到 `analysis_failed`。恢复后 10 个 result SHA 与故障前一致 |
| `verify` 与独立重绘 | 校验成员与 SHA、端点预测、Best/E30、late mean、种子汇总和正式门槛，重读表格生成 PNG/SVG |
| 历史真包和拒绝路径 | `historical_certification.json` 锚定两个真包。模拟错误 F0 权重字节仅使受影响 seed 为 `INVALID`。缺 Fusion 包及 SHA 不符另有定向验收 |
| 冻结范围保护 | 隔离树中分别注入未登记模块及原模型变动，历史门禁拒绝。恢复后通过，原工作区冻结源码未修改 |
| Ubuntu/V100 | 真实投影读取、GPU 资源、四个远端 F0 的 Best 权重实体、正式训练均待授权的远端预检或执行 |

隔离执行的最初尝试遇到 pytest 同名模块收集、Windows 深路径和临时目录 ACL 问题。最终使用 importlib 收集模式、短隔离根和项目内夹具目录。原始失败日志与最终日志一并保留。Windows 已检查 RUNBOOK 的 PowerShell 语法。Ubuntu 命令按实际入口和审核回执编写，真实运行待授权。
