# V2-R03 文件白名单

本次均为新增文件。同步前以任务交接包中的 SHA256SUMS 为准。基准 checkout 为 `eebc1feec6a6cedd53748d8b4ad6b05e6a592420`。

| 用途 | 路径 |
| --- | --- |
| 配方 | `configs/multidag_cl/v2_r03/seed100.yaml` |
| 冻结规范 | `scripts/runtime/multidag_cl_v2_r03/spec.py` |
| 可微目标 | `scripts/runtime/multidag_cl_v2_r03/objective.py` |
| 独立数学与梯度探针 | `scripts/runtime/multidag_cl_v2_r03/qualification.py` |
| 历史、结构和资源预检 | `scripts/runtime/multidag_cl_v2_r03/preflight.py` |
| 训练适配器 | `scripts/runtime/multidag_cl_v2_r03/runtime.py` |
| CLI | `scripts/workflows/benchmarks/run_merc_v2_r03.py` |
| 分析与归档 | `scripts/analysis/models/multidag_cl/v2_r03_analysis.py` |
| 目标与梯度测试 | `tests/models/multidag_cl/v2_r03/test_objective.py` |
| 流程与预检测试 | `tests/models/multidag_cl/v2_r03/test_workflow.py` |
| 报告与任务登记 | `docs/research/r2_implementation_003/` 中本次 ZIP 所列的报告及 `TASK_STATE.yaml` |

交接 ZIP、合成分析回执及运行证据在 `tmp/r2_implementation_003/`。该目录不参与源码同步。合成 checkpoint 仅留本地任务目录。
