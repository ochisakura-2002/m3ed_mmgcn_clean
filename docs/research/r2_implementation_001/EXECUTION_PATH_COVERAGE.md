# 执行路径覆盖

| 路径 | 实际接口和覆盖 | 结果 |
|---|---|---|
| 独立入口、参数预算 | `run_merc_v2_r01_r.main/parse/locations`、`spec.load_recipe`，help、plan、Windows formal 拒绝、篡改 YAML、重复批次 | LOCAL PASS |
| 源码闭包 | `source_hashes`、直接导入符号解析。149 件 HEAD 依赖与 8 件候选代码/配置的独立快照跑实际入口 | LOCAL PASS |
| 原共享编码 | `DeepIntegrated003(PRODUCT)`、`ResidualEncoder.forward`，逐张量对照，原 gate=1 时同轮 V1 证据及 V1/V2 合成训练中 dropout RNG 对照 | LOCAL PASS |
| 预测空间和融合 | `helmert/condition/V2R01R.encode`，正交、概率坐标复原、可用对与 AV 梯度 | LOCAL PASS |
| 因果历史 | `history_rows/HistoryState.read/advance/V2R01R.step`，直接求和、边界、同人/双来源、ID 交换/第三拒绝、padding 与全缺失、独立对话、批流和未来扰动 | LOCAL PASS |
| 目标与梯度 | `objectives/Runtime.train_step`、`masked_cross_entropy`，有效分母、三类梯度路径、阶段边界、一次 dropout、AdamW、clip 与非有限拒绝 | LOCAL PASS |
| 评价及选点 | `CandidateRuntime.evaluate/fit_metrics/endpoint_report`、`AuditRuntime.evaluate`、`ValidationCheckpointSelector.update` | LOCAL PASS |
| checkpoint 与续训 | `train_arm/read_completed_arm`、`TrainDevRuntime.save_epoch/resume`、`Runtime.validate_checkpoint/export_deploy`，严格 reload 及连续与恢复逐张量 | LOCAL PASS |
| 导出和归档 | `v2_r01_r_analysis.export/verify`、`_collect_endpoint`、`write_table`、`pack_verified`，原始表/图、配对迁移、zip 外部校验、实际 tar 重读、分析归档恢复 | LOCAL PASS |
| 历史错误、冻结身份 | `reference.load_reference`、`optional_asset`、`verify_frozen_source`，缺失 3、SHA 冲突 4、冻结源码 73 件通过 | LOCAL PASS / REAL ASSET_UNAVAILABLE |
| 原 P 历史数据 | `read_paired/certify_original`、原与复用预测逐行比较、`load_inputs`，有真实归档才走正式分支 | REMOTE REQUIRED |
| V100、正式入口 | `_formal_host`/`formal_environment`、`deployment_probe(measure=True)`、批准回执、210 步、原真实 RNG、正式 resume/collect | NOT RUN |
| Protocol B 与 Test | 无相应执行入口。归档与 checkpoint 复用既有 HOLD 校验 | DEFERRED / HOLD |

静态跨模块符号和签名检查在候选文件中进行。数据路径区分有效 utterance 模态 mask、padding mask 与伪造的 Test split。单步没有 caller 提供的标签。未来正样本仍可参与离线总体损失的反向传播，批前向保持严格过去。
