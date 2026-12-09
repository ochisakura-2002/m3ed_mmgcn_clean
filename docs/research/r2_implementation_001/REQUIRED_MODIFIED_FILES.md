# 本任务文件白名单

候选文件独立于冻结源码。同步由用户控制。

| 用途 | 路径 |
|---|---|
| 模型 | `models/experimental/v2_r01_r/model.py` |
| 严格历史、环形状态 | `models/experimental/v2_r01_r/history.py` |
| 锁定实验 | `configs/multidag_cl/v2_r01_r/seed100.yaml` |
| 配方身份 | `scripts/runtime/multidag_cl_v2_r01_r/spec.py` |
| 历史只读桥 | `scripts/runtime/multidag_cl_v2_r01_r/reference.py` |
| 训练运行时 | `scripts/runtime/multidag_cl_v2_r01_r/runtime.py` |
| 分析、图表、归档校验 | `scripts/analysis/models/multidag_cl/v2_r01_r_analysis.py` |
| 唯一入口 | `scripts/workflows/benchmarks/run_merc_v2_r01_r.py` |
| 模型验收 | `tests/models/multidag_cl/v2_r01_r/test_model.py` |
| 训练/接口验收 | `tests/models/multidag_cl/v2_r01_r/test_runtime.py` |
| 实施摘要 | `docs/research/r2_implementation_001/IMPLEMENTATION_REPORT.md` |
| 数学符合性 | `docs/research/r2_implementation_001/MATHEMATICAL_CONFORMANCE.md` |
| 测试结果 | `docs/research/r2_implementation_001/TEST_REPORT.md` |
| 执行路径 | `docs/research/r2_implementation_001/EXECUTION_PATH_COVERAGE.md` |
| 操作交接 | `docs/research/r2_implementation_001/RUNBOOK.md` |
| 科学合同 | `docs/research/r2_implementation_001/SCIENTIFIC_CONTRACT.md` |
| 本白名单 | `docs/research/r2_implementation_001/REQUIRED_MODIFIED_FILES.md` |
| 工作树保护 | `docs/research/r2_implementation_001/UNRELATED_DIRTY_FILES.md` |

`models/experimental` 是候选隔离位置。旧历史认证也检查 `models/multidag_cl` 下新增文件，沿用其范围才能保留冻结认证。交接 ZIP 和合成分析在 `tmp/` 下，不纳入同步白名单。
