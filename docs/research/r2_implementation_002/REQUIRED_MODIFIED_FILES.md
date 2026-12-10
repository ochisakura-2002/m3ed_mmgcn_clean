# 本轮文件白名单

仓库中全部为新增文件，冻结 V1、V2-R01-R 和公共运行时的原路径保持历史身份。候选运行依赖原 `fcf64a181019b89fa50d6fcbb67d50688c6f54f2` 已跟踪源码和以下覆盖层，和本地其他未提交文件隔离复核。

| 用途 | 路径 |
| --- | --- |
| 候选 YAML | `configs/multidag_cl/v2_r02_cs/seed100.yaml` |
| 配方 | `scripts/runtime/multidag_cl_v2_r02_cs/spec.py` |
| 构造与随机重放 | `scripts/runtime/multidag_cl_v2_r02_cs/pairing.py` |
| 静态身份和覆盖 | `scripts/runtime/multidag_cl_v2_r02_cs/coverage.py` |
| 隔离训练适配器与恢复 | `scripts/runtime/multidag_cl_v2_r02_cs/runtime.py` |
| 数学、部署和资源探针 | `scripts/runtime/multidag_cl_v2_r02_cs/probe.py` |
| CLI 与批次事务 | `scripts/workflows/benchmarks/run_merc_v2_r02_cs.py` |
| 分析与归档 | `scripts/analysis/models/multidag_cl/v2_r02_cs_analysis.py` |
| 配对验收 | `tests/models/multidag_cl/v2_r02_cs/test_pairing.py` |
| 模型及运行验收 | `tests/models/multidag_cl/v2_r02_cs/test_runtime.py` |
| 事务及门禁验收 | `tests/models/multidag_cl/v2_r02_cs/test_workflow.py` |
| 九份报告 | `docs/research/r2_implementation_002/` 下本次 ZIP 收录的 Markdown |

`tmp/r2_implementation_002/` 内的交接 ZIP、证据 JSON、试验归档、checkpoint 与候选临时快照无需进入 Git。人工同步时逐路径暂存并核对 `git diff --cached --name-status` 和 `git diff --cached --check`。交接 ZIP 的 `SHA256SUMS.txt` 与其同目录外层 `.sha256` 分别登记内容与归档字节身份。
