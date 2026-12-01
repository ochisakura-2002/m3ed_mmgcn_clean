# PM-TRE 接口与执行路径

WORKSTREAM 为 MULTIDAG，任务源码以审查包 `review_evidence/source_manifest.json` 为准。下表列关键接口。逐条 import 解析、实际签名与调用文件行号见 `review_evidence/static_interfaces.json`。

| 调用端 | 真实接口 | 数据、调用分支与证据 |
|---|---|---|
| `models/experimental/multidag_cl_design006_pair_moment.py:67,115` | `models.multidag_cl.deep_integrated_003.model.DeepIntegrated003(PRODUCT)`、`ResidualEncoder.forward(values, visible)`、`interaction_pairs(factors, availability, additive=False)` | 同环境构造的三 encoder 含 factor 和两 L0 head。TA/TV 分别产生 64D，精确掩码由布尔位决定。模型测试核验共有张量与梯度。 |
| `models/experimental/multidag_cl_design006_pair_moment.py:194` | `PairMoment.forward(*, text_features, audio_features, visual_features, lengths, speaker_ids_int, attention_mask, active_modalities=None, availability=None, collect_mechanism=False)` | 三路 FP32 特征为 [B,L,1024/1582/342]。有效长度和说话人用 int64，mask 为 bool 或二值 int64。可用位为 bool [B,L,3]，按 A、V、T。返回 `h_ta` 1477D、`logits_ta`、`prob_ta`、`mask`，训练端取辅助 logits。诊断显式启用后返回格内矩与格输出。 |
| `models/experimental/multidag_cl_design006_pair_moment.py:108,226,230` | `deployment()`、`initial_state()`、`step(state, *, text_features, audio_features, visual_features, speaker_id, active_modalities=None, availability=None)` | 部署副本严格读取主路张量。step 输入一条话语的三路向量、合法说话人和可选 bool [3]。返回 6D logits 及下一状态。调用方为每对话保存 [2,4,709] FP32 和已见 ID、有效步数，重置时重新调用 initial_state。 |
| `scripts/runtime/multidag_cl_design006_pair_moment/runtime.py:45,105,192` | `CandidateRuntime`、`dropout_trace(layer, *, capture_mask)`、`objectives(output, labels, main_ce)`、`AuditRuntime.save_epoch(directory, *, epoch, dev, epoch_complete=True)` | 复用 Train/Dev 验证、CL_OFF loader、硬 CE 和 L0、selector 及 checkpoint 事务。PM 的 `observe_update` 核验 512D 候选训练轨迹。训练 step 核验身份和各分母后更新。 |
| `scripts/workflows/benchmarks/run_merc_design006_pair_moment.py:98,121,186` | CIE `history_check(paths, required=...)`、`formal_environment(historical)`、`load_inputs(directory, frozen, historical, evidence)`、`Runtime.audit_sampler(epochs=...)` | P2/CIE 认证归档与 F0 桥。投影仅 Train/Dev，正式要求三份历史来源、原 P 完整初值及 tape。CPU 走 `SyntheticDialogues`。 |
| `scripts/workflows/benchmarks/run_merc_design006_pair_moment.py:247,283` | E1 `train_arm(runtime, run, epochs=..., resume=..., stop_after=...)`、`load_checkpoint(path, device)` | 保留 last、Best、部署三种 SHA 与原 selector。恢复需要 task、date、batch、源码、预检、模型、优化器、采样和 RNG 身份。 |
| `scripts/analysis/models/multidag_cl/design006_pair_moment_analysis.py:48,111,181` | `_campaign_epochs`、`_collect_endpoint`、`_verify_predictions`、`bootstrap_draws(expected)`、`pack_verified(directory, archive, inventory)` | 归档按实际表和预测复算，保留 2000 次、seed7100 的对话级配对区间。同一人群须按逐话语 ID 和标签认证。PNG/SVG 可由随包脚本重画。 |

## 实际路径覆盖

| 路径 | 本地证据 | 后续证据 |
|---|---|---|
| plan、source-manifest、help | 真实 CLI 退出 0。错误 split 和正式 HEAD 拒绝。隔离快照的 source-manifest 与工作区逐项一致。 | 同步后复核批准 HEAD、冻结闭包和空暂存。 |
| history-check | 返回 REMOTE_REQUIRED。Fusion 外层 SHA 命中。P 资产缺失。P2 真实解析器在同 schema fixture 拒绝错误外层和成员 SHA。实际比较器处理合成 P/F0 endpoint。 | 认证 P 原始、P 配对和 Fusion 桥，核对投影。 |
| smoke、run、选点 | CPU 合成两 epoch 使用正式事务、真实 selector 和 AdamW。五个测试含模型与运行集成。 | 真实 CUDA 环境及正式数据，待批准。 |
| status、resume-training | E1 暂停，恢复至 E2。模型、优化器、RNG、selector、批次身份和 Best/E2 逐值一致。重复流程、锁冲突、错误回执及外批 checkpoint 拒绝。 | 原批次正式恢复仍需同环境。 |
| resume-analysis、collect、verify | 分析故障后续跑，result SHA 保持一致。回传、PNG/SVG 重绘、成员篡改和外批归档拒绝。隔离快照已走 smoke→collect→verify。 | 正式 P/F0 回传以真实历史资产验证。 |
| preflight | CPU 的 dry backward、因果及部署、零 optimizer 更新已执行。 | 授权后执行 V100、真实典型/上界批、三模型计时和单步计时。 |
