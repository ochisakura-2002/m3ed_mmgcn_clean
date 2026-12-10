# R2-IMPLEMENTATION-003 实施报告

日期 2026-12-10。WORKSTREAM = MULTIDAG。Windows guard 通过，实际分支 `feat/multidag-cl-paper-reimplementation`，HEAD `eebc1feec6a6cedd53748d8b4ad6b05e6a592420`。首次误选 ASYMMETRIC_MERC，guard 拒绝后依据任务指定分支更正，随后才开始修改。未执行 Git 写入、远端操作、真实训练或真实推理。Test HOLD。

版本 YAML、训练适配器、CLI、预检、分析和专项测试均为新增文件。模型、参数、原数据读取流程、部署和 V1 训练路径继续调用已冻结实现。原 RNG 复用，无新训练随机流。R01-R/R02-CS 保持 STOP_PRESERVE，Protocol B 保持诊断用途。正式结果与科研裁决待独立审批。

| 实际接入 | 源定义与接口 |
| --- | --- |
| `objective.representations` | `multidag_cl_protocol_b.diagnostics.split_history(model, output, speakers)` 返回每层两槽、当前、同人、他人。`reference_history` 是 FP64 参考 |
| `Runtime.train_step` | 继承 `multidag_cl_deep_integrated_003.runtime.CandidateRuntime` 构造、forward、采样和优化器。`objectives(output, labels, main_ce)` 返回 L0 标量字典与分母。`observe_dropout(layer)` 记录实际主调用 |
| `Runtime.save_epoch`、`Batch.train_and_export` | `TrainDevRuntime.save_epoch(directory, epoch=…, dev=…)`，`multidag_cl_e1.runtime.train_arm(runtime, run, epochs=…, resume=…, stop_after=…)`，`read_completed(runtime, run, epochs=…)` 使用原 checkpoint/optimizer/RNG/selector 校验 |
| `Batch.formal_structure` | `multidag_cl_v2_r01_r.reference.load_reference(paired_path, original_path)` 返回可用性回执及原预测、tape、初始化、RNG 链。`preflight.structure` 读投影证书和 manifest |
| `Batch.gpu_preflight` | 原 `formal_environment(historical)`、`_v1_initialization(rng)`、原 CHAIN04 `deployment_probe(model)` 加本轮隔离梯度和资源探针 |
| 正式加载和机制回传 | `original_dev_alignment.load_inputs(directory, frozen, historical, evidence)` 返回 datasets、entries、projection、summary。原 `_collect_endpoint` 匹配预测/人口/指标。原 dialogue bootstrap 与 `pack_verified` 原子发布 |

已从本地四份权威工程 ZIP 核查身份及相关源码。正式 B 预测、B 预检归档和第一阶段最终结项包未在当前可访问的本地来源找到。它们的历史身份来自研究交接的 provenance。V1 原始与 paired5seed A 正式运行归档也未在当前工作区默认路径找到，`history-check` 返回 `ASSET_UNAVAILABLE`。正式证据依赖这些 A 归档重新认证。已找到的 V1 冻结链交接用于源码和历史机制核对。

完成状态与数值分别记录在 [测试报告](TEST_REPORT.md)、[数学资格](MATHEMATICAL_CONFORMANCE.md) 和 [预检规格](REAL_PREFLIGHT_SPEC.md)。
