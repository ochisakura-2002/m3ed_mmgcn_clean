# SPAR-ERC 原划分 −P 的来源与实现核查

本说明对应任务 01 的 P0.3。范围限于历史 Train/Dev 输入契约、仓库实现和已有来源记录。**已核实**表示能定位到本版源码或特定历史文档。**存在问题**指出旧流程的局限及容易写错的口径。**无法核实**表示缺少能与实际特征字节绑定的证据。服务器本轮是否取得投影、对话交集和权重实测状态以本包运行记录为准。没有运行记录的项目保持待核。

行号从 1 开始。下文 `RT/名称/文件` 展开为仓库中的 `scripts/runtime/multidag_cl_名称/文件`，其余路径相对仓库根目录。历史构建器和旧加载器仅作代码取证。R49 不运行整包读取或旧导出程序，不训练、不重选轮、不改变 R16 shared，Test HOLD，表 9 两行六格留空。

## 1　输入、监督和划分

### IEMOCAP

| 状态 | 核查事项 | 依据 |
|---|---|---|
| 已核实 | 原划分采用保存的对话清单。Train 100 段 4830 句，Dev 20 段 980 句。数据版本为 `asymmetric_merc_v1`，特征格式为 `iemocap_asym_tav_t1024_v1`。类别按编号 0 至 5 排为 hap、sad、neu、ang、exc、fru。标签取当前清单中的 benchmark 类别，与资产内编号和类别名交叉校验。 | `datasets/iemocap/tav_full_audit_dataset.py` 第 16–24、109–129、141–150 行，`models/multidag_cl/ta_v0/config.py` 第 5 行 |
| 已核实 | 构建器沿用规范 TA 包的文本 1024 维和音频 1582 维。视觉 342 维来自历史资产第 5 号槽，按音频向量指纹确定历史行，检验唯一性、说话人、顺序、划分及标签。历史视觉资产的情绪标签不参与当前监督。这里能确认构建规则，未重建特征。 | `scripts/data/build/multidag_cl/build_tav_t1024_v1.py` 第 32–67、74–117 行 |
| 已核实 | `tav_train_dev_projection_v1` 包含隔离的 `train_dev_tav.pkl`、输入行清单和来源收据。加载器先验文件摘要、来源身份、行序及划分，再读取独立包。为适配原验证器，仅在内存加一个空结构槽。校验器检查跨划分对话重复、行号、顺序与说话人。 | `RT/v2_r01_r/spec.py` 第 22–27 行，`RT/supplement/inputs.py` 第 108–114 行，`scripts/analysis/models/multidag_cl/pairwise_preflight_inputs.py` 第 93–131 行，`datasets/iemocap/tav_full_audit_dataset.py` 第 59–102 行 |
| 无法核实 | 现有文档能追到规范 TA 包、视觉历史行和音频指纹。文本具体检查点、分词与池化，音频配置与切段，视觉提取器与选脸规则均缺少完整的同源证明。三路上游的监督标签、训练人口、是否使用未来话轮、整段统计及归一化拟合划分仍待核。文档中的编码器名称线索不足以认证实际版本。 | `docs/research/r2_diagnosis_implementation_005/04_POPULATION_LEAKAGE_PROVENANCE.md` 第 29–37 行，`docs/research/tav_full_audit_v1/TAV_FULL_AUDIT_SOURCE_AUDIT.md` 第 19 行。本处仅引用特征来源段落，不沿用该文档的其他划分实验 |

### MELD

| 状态 | 核查事项 | 依据 |
|---|---|---|
| 已核实 | 供给特征来自 MMGCN 工程登记的 `MELD_features_raw1.pkl`。原 SHA-256 为 `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0`。第 3、4、5 号槽分别为 T600、A300、V342，第 2 号槽为七类情绪标签，按 0 至 6 排为 neutral、surprise、fear、sadness、joy、disgust、anger。 | `RT/parallel_study/spec.py` 第 13 行，`RT/parallel_study/meld_data.py` 第 21–28、54–81 行 |
| 已核实 | 旧映射按固定对话键划分。Train 用 0 至 1038 中除 60 外的键，1038 段 9989 句。Dev 用 1039 至 1152，114 段 1109 句。按原话轮顺序批量转成 float32。独立分包保留长度、对话键、整数说话人、标签及三路特征。检查 NPZ 字段、维度、有限值、全零计数、段内顺序和历史人口摘要，禁止 NPZ 内 pickle。 | `RT/parallel_study/meld_data.py` 第 24–28、54–81 行，`RT/meld_tuning/project_once.py` 第 56–71 行，`RT/supplement/inputs.py` 第 43–46、57–105 行，`RT/parallel_study/meld_runtime.py` 第 43–45 行，`RT/r42/history.py` 第 16–18、112 行 |
| 存在问题 | 旧加载器先把混合容器解码到内存，然后索引 Train/Dev。历史 Test 加载器、前向和评测计数无法反映底层解码。R49 仅接受已有的 `r29_train_dev_v1` 两个 NPZ 和清单，清单摘要以 `984d798e1a62` 开头。投影缺失须跳过。 | `RT/parallel_study/meld_data.py` 第 1–6、42–51 行，`RT/parallel_study/meld_runtime.py` 第 48–61 行，`RT/meld_tuning/project_once.py` 第 56–71 行，`RT/supplement/inputs.py` 第 88–105 行 |
| 已核实 | 旧导出要求每个话轮对应九维 0/1 向量且恰有一个 1，取 argmax 得到 0 至 8。投影加载按对话、轮次、编码和标签核对历史摘要，模型要求填充位为 −1。 | `RT/parallel_study/meld_data.py` 第 61–70 行，`RT/parallel_study/meld_runtime.py` 第 43–45、64–76 行，`RT/speaker_bands/model.py` 第 174–184 行 |
| 无法核实 | 九维向量形式合法只保证每句一个编码。整数投影不含独立人物真值，无法单独证明同一对话中同人始终同码或不同人绝不共享编码。跨对话复用编号本身不能视为冲突。若无可对齐的获准身份记录，人物冲突数应记待核。独立编号区间也不能排除改号后同内容重复。 | `RT/meld_tuning/project_once.py` 第 60–70 行，`RT/supplement/inputs.py` 第 57–85 行 |
| 无法核实 | 原文件路径、摘要和维度可追溯。现有加载及导出代码没有提供与原三路向量绑定的提取器训练日志、标签监督范围、上下文方向、池化与标准化拟合划分。无法据此确认上游只看当前或过去，或确认上游仅据 Train 拟合。 | `RT/parallel_study/meld_data.py` 第 21–28、54–81 行，`RT/meld_tuning/project_once.py` 第 56–71 行 |

**两库共有边界。** 已核实下游加载阶段按保存行取向量，未见在 Train 或 Dev 上另拟合语料均值和方差。局部编码器用线性层和逐话轮隐藏维的 LayerNorm，随后按可见性屏蔽。该运算不产生跨样本的拟合统计。下游只用当前及严格历史节点，无法据此确认预先提取的特征符合在线因果条件。检测到跨划分重叠或异常监督来源时，须隔离受影响结果。上游未证实的部分不作无泄漏承诺。

依据为 `datasets/iemocap/tav_full_audit_dataset.py` 第 141–166 行，`RT/parallel_study/meld_data.py` 第 71–81 行，`RT/context_fusion/model.py` 第 109–121 行，`models/multidag_cl/deep_integrated_003/model.py` 第 58–82 行，`RT/parallel_study/meld_model.py` 第 65–72 行。MELD 旧批处理由 `labels.ge(0)` 生成有效位置掩码，合法类别均非负、填充为 −1，送入模型前移除标签。类别编号不作为模型特征。见 `RT/parallel_study/meld_runtime.py` 第 64–76 行。

## 2　原选中轮与摘要

- **已核实**　S 对应 `no_prototype`。历史五种子表中 2026 复用 R18，另外四个种子来自 R19。IEMOCAP 的 M 取 R37 `np_adjacent_matched`，MELD 的 M 取 R42 同名对照。R42 中 IEMOCAP 训练集只有 4298 句并使用固定末轮，须排除。原划分采用 Dev W-F1 最高、同分取交叉熵更低、再同分取更早的历史选中轮。
- **已核实**　`best_state` 复制训练模型的完整 `state_dict`。`best_sha256` 是 `torch.save` 写成的 `best.pt` 文件字节 SHA-256。R42 预测记录的 `checkpoint_sha256` 取这个字段。初始化按参数名和原始张量字节计算的摘要、配置摘要、预测摘要、部署子集摘要均另有含义。重新序列化的内存权重不能直接比对原文件摘要。
- **待现场核实**　任务表每个权重的文件可得性、实测摘要和逐句重放，以逐项清单为准。历史记录可复算原规则配对，不能据此生成同权重切换后的结果。历史缺失时不重训、不开新选轮。

来源为 `configs/multidag_cl/seed_study/paired.json` 第 58–70、83–105 行，`RT/r37/history.py` 第 72–79 行，`RT/r37/training.py` 第 21–33、204–228 行，`RT/r42/history.py` 第 45–62 行，`RT/r42/training.py` 第 24–37、46–58、92–95、332–344、361–372 行，`RT/r42/report.py` 第 40–49、53–59 行。选轮与摘要依据为 `RT/parallel_study/meld_runtime.py` 第 141–160 行，`RT/paper_validation/engine.py` 第 45–47、190–200 行和 `RT/seed_study/engine.py` 第 115–138 行。

## 3　训练目标、辅助位置和推理

| 状态 | 核查结果 | 依据 |
|---|---|---|
| 已核实 | `hard_ce` 仍采用同一组共享参数的**两个训练视图**。先在保存并恢复随机数状态的上下文中执行带差分视图，再执行无差分视图，两个有效话轮硬标签交叉熵取等权平均。此模式无原型项和辅助项。单视图分支另有 `single_delta` 和 `half_delta`。其他普通基线的 CE 路径须分别看实现。 | `RT/seed_study/models.py` 第 93–116 行，`RT/paper_validation/spec.py` 第 12–13 行，`RT/paper_validation/training.py` 第 36–64 行，`RT/speaker_bridge/training.py` 第 110–115 行，`RT/speaker_bridge/spec.py` 第 14–16 行，`RT/speaker_bridge/model.py` 第 96–117 行 |
| 已核实 | 两库 S、M 的 −P 均去掉原型监督，保留双视图与两个辅助项。M 的建模入口选择 `adjacent_matched`，训练时显式传入损失名 `no_prototype`。单视图损失为主 CE 加 0.1 倍文本 CE 与 0.1 倍 AV CE，最终取两视图均值。| `RT/r37/training.py` 第 21–33、101–104、204–206 行，`RT/r42/training.py` 第 24–37、92–95、332–334 行，`RT/seed_study/training.py` 第 101–109 行，`RT/seed_study/models.py` 第 110–116 行，`RT/paper_validation/training.py` 第 55–64 行 |
| 已核实 | 两个辅助分类头使用当前句局部文本因子及拼接的音频、视觉因子，监督目标均为当前句情绪。主分类头读取图上下文。辅助头虽在函数后段调用，取值点仍在图传播及差分修正之前。部署时去掉辅助头。 | `RT/speaker_bands/model.py` 第 130–156、174–195 行，`RT/context_fusion/model.py` 第 109–121 行，`RT/speaker_bridge/model.py` 第 89–94、124–134 行 |
| 已核实 | 文本辅助项使用有效可见文本。IEMOCAP 的 AV 辅助项要求 A、V **同时可见**，MELD 要求二者**至少一个可见**。若无可监督 AV 项，该项记零。该差异只涉及训练辅助掩码。 | `RT/deep_integrated_003/runtime.py` 第 32–45 行，`RT/deep_integrated_003/spec.py` 第 20 行，`RT/parallel_study/meld_runtime.py` 第 79–86 行，`RT/parallel_study/spec.py` 第 12 行 |
| 已核实 | 推理只走一次共享图。差分先经无偏置线性映射和 tanh，再乘 0.5 加到交互块。该系数不改变图传播的初始残差，也不做两个视图的预测平均。 | `RT/paper_validation/ablation.py` 第 65–68、96–105、140–142、169–171 行，`RT/speaker_change/model.py` 第 23–42 行，`RT/speaker_bridge/model.py` 第 83–105 行 |

## 4　参照、模态与末跳对照

**已核实，参照和传播分开。** S 在同一对话的严格过去取最近本人话轮。M 先按真实说话人判断本人是否说过话，满足条件才在差分检索中把说话人视为同一编号以取紧邻前句。首次发言的目标无参照，但仍可作为后续来源。真实说话人关系保留在传播图。三路共用同一参照，选定后按模态分别检查两端是否可用，缺一端该模态差分即为零，不回溯。两个文本调制项分别用当前文本乘 A 和 V 差分。无参照句保留局部节点并参加整库评分。换参照可能使更早的节点变化传给后续话轮。

依据为 `RT/role_decoder/model.py` 第 24–31 行，`RT/seed_study/models.py` 第 18–32、99–100 行，`RT/speaker_change/model.py` 第 30–42 行，`RT/speaker_bands/model.py` 第 139–146、182–187 行和 `RT/paper_validation/training.py` 第 103–120 行。

**已核实，关模态有独立开关。** IEMOCAP 默认有效句三路皆可用，只有显式可见性或活动模态集合会额外关路。MELD 的 A、V 全零向量按不可用处理，T 在有效句始终可用。这是特征层约定，全零向量不能单独证明传感器实际缺失。

- `off` 对原先可见的位置清零输入并显式撤销可见性，关闭对应编码输出、交互和相关差分，时间位置及图仍保留。
- `zero` 清零原始输入，沿用默认可见性逻辑。IEMOCAP 三路和 MELD 文本可能仍由线性层偏置等产生表示。MELD 音频、视觉在默认路径会重算非零标记，置零可同时导致关闭。缺失分组和主动干预须分开报告。
- R37 的 IEMOCAP −P 掩码实验先严格载入选中权重并核对原始预测，再复用共享部署接口。不能将其他模式的探针结果直接当作 −P 对照。

依据为 `RT/speaker_reference/model.py` 第 38–48 行，`RT/speaker_bands/model.py` 第 174–185 行，`models/multidag_cl/deep_integrated_003/model.py` 第 58–82 行，`RT/supplement/probes.py` 第 46–55、69–106、113–145 行和 `RT/r37/masks.py` 第 40–56 行。

**已核实，末跳按当前边的直接发送者归组。** 原模型按最初来源话轮的说话人与目标说话人是否一致归组。IEMOCAP 追踪两人的独立来源轨迹，MELD 先传播来源权重、再按源与目标的关系划分。`np_last_hop` 每层先把入边核按直接发送者与目标是否同人分开，再乘上一层未经缩放的传播权重。自环归本人，初始残差进入本人组，历史质量计算排除当前原始项。自环携带的更早消息仍随自环归本人。两组缩放只用于当前层读出，下一层沿用未缩放的完整传播。参照检索继续沿用原规则。该实验与紧邻前句参照 M 分开。

依据为 `RT/source_mass/model.py` 第 19–29、43–79、118–147 行，`RT/r37/training.py` 第 21–33 行，`RT/supplement/controls.py` 第 39–89 行，`models/multidag_cl/paper_reimplementation/graph.py` 第 91–107 行。

本说明只支持在既有供给特征条件下解读 Dev 诊断。换参照也会改变时间距离和两端模态可见性，不能单独识别说话人身份的因果效应。局部拼接与全局切换的分数差也不能当作传播贡献率。
