# 4. 人口、泄漏与输入来源

## 训练与评价人口

仅原 Protocol A 的 Train 4,830 条 / 100 对话。沿用 Protocol B 角色，保留 6 类顺序 `hap,sad,neu,ang,exc,fru`、Session/演员键、原对话和 canonical 话语顺序。

| 外留出 | Probe/编码器拟合侧 Sessions | 拟合对话 / 话语 | 评价对话 / 话语 |
|---|---|---:|---:|
| Ses01 | 02、03、04 | 72 / 3,457 | 28 / 1,373 |
| Ses02 | 01、03、04 | 70 / 3,474 | 30 / 1,356 |
| Ses03 | 01、02、04 | 68 / 3,261 | 32 / 1,569 |
| Ses04 | 01、02、03 | 90 / 4,298 | 10 / 532 |

官方 B 的 32 份角色、六条内拟合轨迹及历史预算锁已在 R2-RESEARCH-003 逐项复核。每外折的三个内视图以其中两个 Session 拟合、第三个验证，外折 Session 从拟合和选点两侧排除。根据三个内验证 W-F1 等权均值、硬 NLL、更新数依次选点，四折均取 U30。外层从冻结随机初始化独立重拟合三个 Session，再在第四个 Session 推理。当前 `protocol.py`、`training.py`、V1 `model.py` 的 LF SHA 均与历史正式 B 记录相符。本设计可复用其隔离合同，实际权重仍须逐份验明。Probe 拟合侧的 p 表示来自见过这些训练行的编码器，外层 p 表示来自未见的 Session。这个分布落差是诊断限制之一。 [`docs/research/r2_generalization_001/01_SCIENTIFIC_CONTRACT.md`；`docs/research/r2_research_003/{01_PROTOCOL_B_EVIDENCE_REVIEW,SOURCE_PROVENANCE}.md`]

### 资产状态与开跑前验收

| 资产 | 静态核验与可用性 |
|---|---|
| Protocol B 正式 ZIP | `r2_generalization_v1_seed100_01.zip`，已登记 SHA `6702a7ecaab09f6ccc93737e9406133e4adc483745a1c39dd9e6598173505632`，运行 HEAD `eebc1feec6a6cedd53748d8b4ad6b05e6a592420`。本轮复用先前已认证的 R2-RESEARCH-003 回执，本地定向检查未找到正式 ZIP。历史轻量 ZIP 的导出名单只有 checkpoint manifest，未交付权重 |
| Protocol B 四个外折权重 | 本地未定位正式字节或可验的已导出私有块。按运行手册在原批次 `outputs/<date>/merc_r2_generalization_001/runs/r2_generalization_v1_seed100_01/outer/Ses01…Ses04/u30.pt` 及同目录 `complete.json` 查验，可由资产持有人提供原路径或授权访问。逐折核对正式 ZIP 的 `outer_checkpoint_manifest.json`、`role_manifests.json`、`budget_lock.json`、`sampler_manifest.json`、FULL 行、checkpoint 文件 SHA、轨迹 tape SHA 和内部 step/identity，再使用已认证架构 strict load。拒绝跨折拼接或替代 checkpoint |
| Protocol A V1 权重 | CHAIN04 已登记 seed100 Best E11 `best_model.pt` SHA `0154b6a54aee39bf7ce9c0b08463f7bd67117e3e7cc1d24b521f48efb976dafe`，deploy `d6df73f53e4763be36721665ca66c84ca5da46d6adac199e0e7202721eea5dc4`。登记 run 路径本地均无文件。两者的编码器已经拟合全 4,830 条，不能代替 B 外折。五 seed 历史认证属于 A 的部署核验 |
| 认证投影 | `train_dev_tav.pkl` `a9f23d0fb2b59abf156222a93e29896a203cf4948908ec3bbbb99cf37744c466`，`model_input_manifest.csv` `9a474e94539154ba4ed72a17b6815c07b9e7b5c12605d71a5e63900744366c43`，`train_dev_provenance.json` `e66dca7bcbceffe15df66f58c31129404144ea80054867efa674a69810f8ac3c`。三者身份与 R04 结构回执相符，合法投影本地未定位，正式 B 资产此前按这些字节认证 |

四折、合法投影和 FULL 预测均验明后才实施联合诊断。合法权重缺失时记录缺哪个 Session、预期摘要和最后已知位置，暂停联合判别。已有经绑定的四折表示可替代编码器导出；否则保留缺项，整组历史模型不自动重训。原 Dev 不进入特征统计、拟合、选择或本方案评分。原 Test 继续 HOLD，只有历史访问状态的元数据用于记录约束。 [`docs/research/r2_generalization_001/RUNBOOK.md`；`docs/research/merc_chain04/HISTORICAL_WEIGHTS.csv`]

## 冻结特征与匹配

| 模态 | 证据确认到哪一层 | 上游未定事项 |
|---|---|---|
| T1024 | V1 投影→正式 TAV→canonical T1024 AB1 TA 包，TAV builder 原样继承 T。历史 MultiDAG 发布 `*_data_roberta_mm.json.feature` 的 `cls[0]` 是 1,024 维文本字段，文件名提供 RoBERTa 线索。当前没有 AB1 文本逐行 payload 到原 JSON 的独立复验。项目自提取 RoBERTa-base 768D 属另一资产 | RoBERTa-Large/[CLS] 来自相关实现线索。确切 checkpoint、tokenizer、pooling、监督人口、输入是否限于当句、转写何时可用均未认证 |
| A1582 | AB1 保留的 canonical A。历史 `cls[1]` → Layer 2 PKL item 4；历史 VA-0 按 little-endian 连续 float32 向量 SHA 逐条精确桥接 5,810 个 Train/Dev 行，匹配唯一且无跨 split | openSMILE IS10 是历史论文家族推断。当前冻结字节缺 extractor/config/version、字段表、分帧/裁切、归一化及拟合人口证书。候选提取器源码不证明当前资产身份 |
| V342 | 作者预提取 `cls[2]` → Layer 2 item 5，经唯一 A1582 指纹定历史 row，转 float32 并按原对话归组。历史 4,830/980 覆盖、无重复或非有限行 | DenseNet、DenseFace、FER+、检测、选脸、逐帧池化、训练人口及对话未来可见性均未证实。S2D768 是另一监督表示，本轮不替换 |

合法用法限于已授权冻结数据的内部诊断，向量作为匿名数值，不假定许可可扩展到再分发或替代资产。冻结包保留 canonical ID、speaker、label、split；bridge 解决对齐，特征维度不能证明提取器。复用时核对 SHA、有效行、顺序及 T/A/V 每折 coverage、显式缺失和全零计数。V1 的 `attention_mask` 排除 padding，padding 特征精确为零，availability 列序 A/V/T；默认所有有效话语三模态可用，显式缺失在编码输出清零。全零有效向量不能自行当作缺失，S2D 资产的 14 条缺口不应用到本总体。

Session 隔离可验证到 V1 编码器和 probe 拟合。上游特征可能由包含该 Session 的 IEMOCAP 监督或全样本归一化生成，也可能使用未来上下文、整对话统计或离线转写。当前这些是未知风险。正式读数须限定为冻结供给特征条件下的开发诊断。若取得证据确认上游跨折标签/统计泄漏或看见未来，相关独立泛化或实时解释无效，先回审。禁止用混合 Test PKL、采集新特征或下载大型预训练模型。 [`docs/reproduction/MULTIDAG_CL_FEATURE_REPRODUCTION_STAGE_C1.md` §Extractor evidence；`docs/research/tav_full_audit_v1/{TAV_FULL_AUDIT_IMPLEMENTATION_REPORT,AUDIO_FINGERPRINT_BRIDGE_IMPLEMENTATION_REPORT}.md`；VA-0 §2–3；`scripts/data/build/multidag_cl/build_tav_t1024_v1.py`；`datasets/iemocap/tav_full_audit_dataset.py`]
