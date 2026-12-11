# 3. 唯一最小配对表征探针

**状态为设计完成，待资产及独立执行授权。** 使用同一个四外折 OOF 方案，同时完成两个组内对照。每折仅导出一次私有块，复用同一份原始数据和历史 FULL 预测。既不重新训练 V1，也不再训练单模态模型或重复 S2D、遮蔽实验。

| 读出臂 | 输入与宽度 | 实际求解参数数 |
|---|---|---:|
| T | 逐话语 T1024 | 6,149 |
| TAV | 原始 [T1024, A1582, V342]，2,948 维 | 17,693 |
| pT | 同一外折 V1 的 pT160 | 965 |
| pTAV | 同一外折 V1 的 [pT160, pA96, pV64]，320 维 | 1,925 |

参数数按 6d+5 个求解坐标，最后一类截距置零以消去平移自由度。输入分组固定为逐话语，采集 V1 `ResidualEncoder.forward` 的第二个 LayerNorm 后、按 availability 清零的 `encoded`，对应 `CandidateOutput.encoded_modalities`。可直接调用已认证 checkpoint 的三路编码器，并在合成输入上确认与 FULL hook 的私有块一致。V1 P-Track 的私有编码逐话语独立，旧 F0 的文本 UniLSTM 不适用于这里。取数在 factor、TA/TV 乘积、图传播和主分类器之前。全程 eval、无梯度。两个 private 臂的 pT 来自同一 TAV 已训练 checkpoint 和同一导出，编码器没有在探针阶段分别重拟合。  [`models/multidag_cl/deep_integrated_003/model.py` 的 `ResidualEncoder` 和 `DeepIntegrated003.forward`；`models/multidag_cl/tav_full_audit_v1/model.py` 的 `TAVOutput`]

## 固定拟合合同

- 按每折 fit 的可见行，对每个块各列拟合 FP64 均值和总体标准差。标准差 ≤1e−8 的列置尺度 1。使用 `(x−mean)/scale/sqrt(d_block)`，d 为登记维度，块总方差受到相同约束，文本列的变换在同组两臂完全一致。缺失块在变换后置零且不加入缺失标志特征。保留所有合法 utterance，padding 排除。全折训练某块完全不可用、样本身份错误、非有限或缺类视为该折资格失败。
- 六类无加权 multinomial Logistic 回归。最小化各训练话语平均 softmax 交叉熵加 `λ/2 × ||W||²_F`。截距不惩罚，λ = 0.001，FP64 稳定 log-sum-exp，零初始化，单 CPU 线程 SciPy L-BFGS-B，maxiter=300、maxfun=1000、maxls=30、ftol=1e−13、gtol=1e−8。目标和梯度需有限，退出成功且最终梯度无穷范数 ≤1e−6 方有效。记录实际版本、停止状态、迭代、目标值和梯度。正则和求解预算预定，外折标签只在所有该轮拟合封存后用于评分。Argmax 平局按类顺序取首项。
- 块缩放控制平均输入尺度，仍有自由参数、谱和有效复杂度差异。若主结果需要用小增量作 H1/H2 证据、增量不清晰或两组差异用于 H2，执行唯一一次容量敏感性检查。使用完全相同的四臂和外折，将固定 λ 降至 0.0001，其余条件相同。触发时报告两表，禁止择优宣称。它检验收缩强度，无法涵盖非线性或彻底匹配容量。两档均为预定的报告条件，没有拟合优胜的参数选择。若合同另经批准改成调参，必须以前述外层的其余三个 Session 做内层留一。私有臂的内层编码器须对应法定两 Session 训练轨迹，内验证 Session 也不能见过，且不得从外折结果选参。本方案不依赖这批内权重。

## 冻结后的评价导出

1. 四个 Session 分别及 pooled OOF 重算 ACC、W-F1、正确数、六类支持，附等权 Session 汇总与留一 Session 方向。每组报告 TAV 减 T；再对两组增量做 Pooled 差中之差。保留每折唯一 ID、标签、预测、六类 logits 和 fold/role/checkpoint 散列，逐行对齐，合并必须恰为 4,830 条。
2. hap/exc、ang/fru、neu/fru 三对，首类为正类，仅真标签落在这两类时用 `z_first−z_second`。AUROC 并列中秩，同时报告二选一 ACC、两类支持和每对的组内差值。各折、pooled 及按 `n_first×n_second` 加权的折内 AUROC 另列。跨折 logit 尺度可能不同，排序仲裁优先折内复现。任一类为零时 AUROC 留空，单类支持 <20 标为低支持。
3. 以文本臂为参照，记录修复 R（错→对）、损害 D（对→错）、净值 R−D、同对/同错和预测一致。交叉核对 `ΔACC = (R−D)/N`。用历史 FULL OOF 的同一 ID、gold、fold 和 checkpoint，报告 R/D 在 FULL 对/错中的交叉计数，以及重点类对中 FULL 仍误排而 private TAV 修复的描述。如有缺失，附全模态可用样本的同一批 OOF 读数，原主总体保持。
4. 以 Session 分层、整段对话为配对块，固定 PCG64 seed7100、2,000 次百分位 bootstrap。每次在各 Session 内等数量有放回，所有臂和 FULL 共用采样索引。给出两组 Δ、G、FULL 错例净修复的区间。区间覆盖当前四折观测对话条件下的波动，模型共享训练人口，未估计新 Session、encoder 重训或 seed 随机性。
