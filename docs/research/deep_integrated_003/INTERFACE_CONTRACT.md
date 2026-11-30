# DESIGN_003 实际接口合同

下表记录生产调用与实际消费者。可执行的 AST 符号检查、定义行号和可检查签名随审核包中的 `AST_IMPORT_CONTRACT.csv` 提供。

| 调用位置 | 实际定义与调用 | 关键返回值和边界 |
|---|---|---|
| `model.py` | `DeepIntegrated003(arm, *, deploy=False, w100_fixture=False)` | 独立训练、部署及 W100 fixture 模型签名，`load_state_dict` 严格核验后复制 |
| `model.py` | `build_causal_utterance_adjacency(attention_mask, lengths, window_past=None, self_loop=False)` 与 `SpeakerRelationBuilder.build(speaker_ids_int, attention_mask)` | [B,L,L] bool receiver/source 邻接及 same/different 关系 |
| `model.py` | `TrackCore(hidden_dim, initial_residual=.1)` 与 `MultiDAGLayer(hidden_dim, collect_diagnostics=False)` | Track 返回四状态，Original 四次调用各取 `.state` |
| `runtime.py` → `AuditRuntime.forward_batch` | `forward_batch(batch, *, split, active_modalities=None)` | 通过原 MODEL_INPUTS 调新模型，返回输出及主 CE，调用方校验有效 mask |
| `runtime.py` → `AuditRuntime`／`FusionAuditRuntime` | `dataset(split)`、`loader(split, epoch=1)`、`_audit_batches(loader, split, epoch)` | 原 collate、CL_OFF 私有采样器、population/order SHA。候选构造单独建立所需字段 |
| `runtime.py` → `AuditRuntime.evaluate`／`FitView` | `evaluate(batches=None, *, split="dev", include_predictions=False, prediction_details=False, …)` | Dev 指标、逐话语详情，Fit 用固定顺序的 Train 视图。Test 被原入口拒绝 |
| `runtime.py` → `TrainDevRuntime` | `checkpoint_payload(epoch, epoch_complete=True)`、`save_epoch(directory, *, epoch, dev, …)`、`resume(path)` | 保存同一 epoch 的参数、优化器、RNG、selector、历史、采样及嵌入式 Best |
| `workflow` → E1 `train_arm` | `train_arm(runtime, run, *, epochs=30, resume=False, stop_after=None)` | 复用 epoch 事务、Best/E30 重载和结果最后提交。候选 `read_completed` 另外核对部署裁剪 |
| `history.py` → F0/E1/PIL | `read_frozen`、`read_reference`、`load_inputs`、`select_baseline`、`source_environment`、`certify_weights` | 原 Stage A/B、正式人口、配方、F0/D0 权重身份及隔离子进程环境合同 |
| `history.py` → E1/PIL 归档 | `verify_bundle(archive)`、`read_history_archive(path, dev_entries, logs, best)` | 已知外包 SHA、B0 选点与 D0 正式轨迹。无权重本地证据时标 REMOTE_REQUIRED |
| `analysis.py` → E1 指标与包工具 | `_collect_endpoint`、`_verify_predictions`、`pack_verified`、`bootstrap_draws` | 复用逐话语独立评分、人口、CSV、bootstrap 及成员 SHA。新表包括机制与联合目标 |

共享 runtime 构造器会检查 `TAV0` 或 `TAVFullAudit` 名义类型和冻结模型身份。候选直接构造实际方法所需的设备、dataset、optimizer、selector、curriculum、采样和 checkpoint 状态，然后复用这些方法。冻结 F0 认证走 `E1Runtime("CTRL") → paired_model → FusionTAV` 原路径。

动态边界包括模型图核选择、可选辅助 logits、`torch.autograd.grad`、逐批生成器、恢复 checkpoint、PIL 历史证书子进程、GPU 资源和发布中断。模型、损失、CPU 生成器、事务、归档实际运行证据见执行路径报告。实际 V100 以及完整正式 PKL 和权重路径待远端补证。
