# CHAIN-04 接口合同

科学身份为 DESIGN_003 P-Track+L0。继承三个上游 JSON 的形状、轴、训练语义及数值标准。审核包中的 `upstream/` 保存接口原件，`UPSTREAM_IDENTITY.json` 绑定签发的 ZIP 和接口 SHA256。

## 训练与部署

- `PTrack(model).dense(**inputs)` 返回原 `CandidateOutput`。训练模式直接调用历史 `DeepIntegrated003.forward` 或 `SeededTrack.forward`。用户仍按原顺序调用 `masked_cross_entropy` 和 `objectives`。正式 full-TAV runtime 的三个分母门禁由原运行时执行。混合缺失和空辅助属于接口测试范围。
- `PTrack(model.eval()).scan(**inputs)` 返回 `DeploymentOutput(logits_ta, prob_ta, mask)`。Dense 和 Scan 接受原 `text_features, audio_features, visual_features, lengths, speaker_ids_int, attention_mask, active_modalities, availability`。
- `initial_state(track_support=False)` 分配一个对话状态。`step(state, speaker_id=..., text_features=..., audio_features=..., visual_features=..., availability=None, active_modalities=None)` 返回 `(logits[6], next_state)`。进入新对话时分配新状态。有效话语使用原因果公共时钟。批量 padding 的 speaker ID 忽略，浮点特征须为精确零。
- 批量和单步使用 FP32。部署要求 eval 模式，入口启用 inference mode 并拒绝 autocast。输入设备须与模型相同。有效 ID 域为非负 int64，每对话最多两人。单步接收 Python int。Tensor 内容属于调用者，状态对象按值推进。
- Step 在输出计算和有限性检查通过后构造新状态。持久化状态包含 FP32 `sums[4,2,384]`、count、按首见排序的 IDs，以及可选 `support[2,4]`。可选支持必须从该对话第一步开始维护。数值状态 12,288 B，支持 8 B。Python 对象开销单列。

## 观测

Dense 和 Scan 加 `observe=True` 返回 `(output, Evidence)`。Step 在启用支持的状态上加 `observe=True` 返回 `(logits, next_state, Evidence)`。

| 字段 | Batch | Step |
|---|---|---|
| h0 | B×L×384 | 384 |
| track_states、strict_history | B×L×2×4×384 | 2×4×384 |
| current_coeff | B×L×4 | 4 |
| speaker_slot、speaker_ids_int、valid | B×L | 标量 |
| availability | B×L×3 | 3 |
| history_speaker_seen | B×L×2 | 2 |
| history_block_available | B×L×2×4 | 2×4 |
| lengths | B | None |

轨道槽按首见来源固定。读出使用当前槽确定 same/other。支持末轴依次为 A、V、T、q，严格历史支持在当前写入前读取。有效全缺失依旧绑定来源、推进计时并累计高层历史。当前系数和所有数值视图的 padding 为零，padding 槽为 -1。Dense 的观测从原 forward 的 h0 和原算子显式重放 TrackCore 的预投影传播，分类使用原 forward。Scan 复用冻结 strict_scan 及原读出，关闭观测时仅保留分类需要的中间张量。

## 权重与数值

seed100 使用历史 `DeepIntegrated003`，其余四个登记种子使用历史 `SeededTrack`。认证先核验整个文件 SHA，再按原 schema 严格加载 Best。原 `deployment()` 与登记的部署状态逐张量比较并作严格重载。原生 `_extra_state`、种子、键、形状、dtype 及内容都参与认证。Snapshot 经 CPU clone 后哈希。逐元素界为 `abs(actual-ref) <= 1e-6 + 1e-5*abs(ref)`。固定 h0 的 M/H/logits 和原生最终 logits/argmax 是必要门槛。原生 h0/M/H 超差记录在数值证据中。
