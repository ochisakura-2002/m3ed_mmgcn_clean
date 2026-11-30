# DESIGN_003 分析归档 schema

`deep_integrated_003_analysis_v1` 中 `Best` 为重新加载的 Dev 最优权重，`E30` 为重新加载的末轮。CPU 合成不足 30 轮时，E30 为末轮别名，真实轮数由 `analysis_protocol.json` 和端点表记录。分类指标为 0–1 分数，差值按 pp 输出，loss 使用自然对数。

| CSV | 键 | 字段与约定 |
|---|---|---|
| `trajectory` | arm, epoch, Fit/Dev | 全轮固定权重 ACC、W-F1、Macro-F1、UAR、主 CE、有效分母、Best 标记 |
| `optimizer_steps` | arm, epoch, step | 主 CE、T/AV、实际加权项、J、各分母、clip 前梯度范数、耗时、Dropout 调用、前后 RNG SHA |
| `training_objective` | arm, epoch | 按各自有效分母聚合的在线主 CE、辅助项及 J |
| `overall_metrics`、`predictions` | arm, endpoint；预测加 utterance_id | 端点评价、正确数、每话语说话人及位置、同说话人前驱、真类、预测、按标签序的六类 logits/prob |
| `per_class`、`confusion`、`reliability` | arm, endpoint 加类／混淆格／bin | 精确计数，按真类行归一化，等宽 ECE10 bin |
| `subgroups`、`r_d_net`、`confusion_migrations`、`paired_bootstrap` | arm, endpoint 加 group／control／metric | SHIFT、STABLE、NO_HISTORY、位置及类别，整对话簇 bootstrap，历史人口与前瞻配对标记 |
| `mechanism`、`diagnostic_samples`、`diagnostic_losses`、`gradient_routing` | arm, epoch 加 quantity 或 parameter_group | 初始化 epoch 0 与每轮固定首个 Dev 对话，无更新。RMS 对有效张量全部元素求均方根，mean_l2 为有效逐话语范数均值，梯度报告加权项范数、覆盖及两两 cosine |
| `fit_dev_gap`、`tail_metrics` | arm, epoch 或 population | Fit−Dev，最后 10 轮均值、峰值轮、末轮相对 Dev Best |
| `epoch_resources`、`resource_identity`、`checkpoint_identity` | arm 加 epoch 或 checkpoint | 实测耗时及峰值、训练与部署参数、更新数、权重相对运行身份及 SHA |
| `historical_trajectory`、`verdicts` | 适用时加入 | 已认证历史轨迹、正式科学门槛字段 |

Track 固定诊断按 p 与 q 分别运行线性图读出并测尺度。Original 图核存在非线性，`diagnostic_samples` 将 Track 分块标为不适用。空分组和未提供的历史项保留缺失状态。

`batch_state.json` 和 `run_identity.json` 提供配方、数据、Git、源码闭包、环境、初始化、人口和 checkpoint 身份。`sampler_tape.json` 给出顺序及 SHA，正式包同时绑定 `preflight.json`。`figure_sources.json` 与 `FIGURE_INDEX.md` 绑定 PNG/SVG 及图源 CSV。归档验证检查成员 SHA、预测人口、独立指标、Best、轮次和图源绑定。大权重与 PKL 保留在授权工作区。
