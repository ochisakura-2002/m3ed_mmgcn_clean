# 科学合同

| 字段 | 固定值 |
|---|---|
| 任务 | R2-IMPLEMENTATION-001 · MULTIDAG |
| 授权 | 用户批准 Windows 工程实施、CPU 合成训练和本地验收 |
| 候选 | V2-R01-R，单臂、seed100 |
| 计算合同 | R2-RESEARCH-001_HANDOFF.zip 内 03、05，SHA256 b91925fe55d2d45d0237c95f2035c54254156072a60d26bcabd8fdbfc8598a11 |
| 第一阶段源 | 正式结项包 01–06，尤其冻结身份、计算、Train/Dev、CHAIN04，ZIP SHA256 987cbe5a0db34c420c218d12d16df60c8231f820bba5b2d0f6dcb2542ad5c747 |
| 冻结边界 | MODEL_V1=FROZEN，PROTOCOL_B=DEFERRED，TEST=HOLD |
| 历史对照 | 原 DESIGN_003 P-Track＋L0，seed100，Best E11，认证后的 980 条 Dev 预测 |
| 端点 | Dev W-F1 最大、主 hard CE 最小、最早轮。同一 Best 报告四指标，另报 E30、E21–E30。 |
| 人口和规模 | ORIGINAL_CT_MULTIDAG_DEV，Train 4,830/100 段，Dev 980/20 段，固定 T1024/A1582/V342、A/V/T 可用性和六类顺序 |
| 正式预算 | 30×7=210 次成功更新，每轮 6×16＋4 段，FP32、CL_OFF、无 scheduler |
| 优化 | AdamW lr=0.0005，betas=(.9,.999)，eps=0.000001，wd=0，foreach=False，clip=5 |
| 参数 | TRAIN_PARAMS=1625036、DEPLOY_PARAMS=1625036 |

候选从种子匹配的冻结原构造抽取同形随机张量，TA/TV、当前分类 384 列及 bias、尾部与非对称编码共享起始值。可用性新增列、AV 投影、三门权重及 bias 初始为零。独立新流种子记录为 10000304。匹配原采样带和一次主 dropout。 [数学符合性](MATHEMATICAL_CONFORMANCE.md)

## 首筛裁决

任务书的新门槛优先于研究包的旧提案。以认证未舍入历史指标计算百分点差，同一 Best 上同时取 ACC 与 W-F1。

| 判定 | 条件 |
|---|---|
| STRONG_GO | ACC ≥ +1.0 pp，W-F1 ≥ +0.5 pp |
| GO | 两项均 ≥ +0.5 pp，未达到 STRONG_GO |
| REVIEW | 两项均正且一项不足 +0.5 pp，或一项达 +0.5 pp 而另一项持平 |
| STOP | 其余完成且有效的比较 |
| INVALID | 身份、数据、因果、数值或正式预算合同失败 |

归档缺失先记 ASSET_UNAVAILABLE，分类保持 NOT_EVALUATED。没有 V1 补跑分支。资源单列。V2 与 V1 同机同步 Step P95 目标比值 ≤1.15，训练更新时间目标比值 ≤1.25，缺同机同 tape 的计时留待后续。正式参数上界 1.75M，状态上界 80 KiB。

首筛结论限制在固定 Dev 人口，该人口和 Train 有 Ses04 演员重合。整臂对照无法单独归因到门、AV、年龄带或辅助日程。GPU 正式训练、真实推理、跨协议、多 seed、组件消融与超参数搜索均需后续授权。Test 维持 HOLD。
