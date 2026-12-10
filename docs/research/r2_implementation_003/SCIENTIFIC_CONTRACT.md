# V2-R03 科研合同

唯一候选从冻结 V1 DESIGN_003 P-Track + L0 的原 seed100 随机起点端到端训练。输入 T1024/A1582/V342，私有宽度 A96/V64/T160，64 维交互因子和原 TA/TV 乘积，当前证据 384 维。保留四层双槽因果传播、无偏关系读出、1920→300→300→6 分类器和 0.4 训练 Dropout。训练和部署分别有 2,326,402 和 2,325,238 个参数。部署参数、MAC、状态增量均为零。

原 Dense FULL 直接产生主 logits 和 L0 三项。辅助从其实际 `h0` 形成当前 `Rc`、同人严格过去 `Rs`、他人严格过去 `Ro`，令 `Rb=Rc+Ro`。辅助确定性分类器采用原 Linear 0/2/5 和 ReLU 1/3，跳过 Dropout 4。`u=C0(Rb)`，`v=C0_detached(Rb.detach()+Rs)`，二者使用同值参数。`b` 从 `u.detach()` 算真类对最强非真类差值，`f` 从 `v` 的真实最强竞争类独立计算。固定六类顺序中选首个并列竞争类。`b<=0` 时 `T=0.10`，否则 `T=min(b,0.10)`。`ReLU(T−f)` 在零点梯度为零。

两个新项分别累加有合法同人严格前驱的有效目标参照 CE 与 hinge，并各除以整批原主目标数 N。总目标 `L_main + .10 L_T + .10 L_AV + .10 L_b + .10 L_s`。加入项不采用调度、额外温度或任何类别、SHIFT、Session 权重。主任务有效目标规则及 availability 由 V1 决定。合法历史位置与其训练目标资格分开。关闭配置时进入原 L0 实际更新方法。开启且无同人前驱时省略两项及分解图。总梯度执行一次反传、一次全局裁剪和一次 AdamW 更新。

`L_b` 的直接梯度到 `Rb` 和共享分类器。`L_s` 的直接表示梯度到 `Rs`，共享分类器权重和偏置、参照表示、目标边际、原 Text/AV 辅头均没有该直接梯度。共享编码与关系读出在参数更新后仍可影响多个来源。

| Protocol A 锁 | 要求 |
| --- | --- |
| 人口与类别 | Train 100 对话/4,830 话语，Dev 20/980，hap/sad/neu/ang/exc/fru，原 Train/Dev-only 投影及有序采样 |
| 学习 | Seed100，30 轮、210 更新，6×16 对话与 4 对话尾批。FP32，CL_OFF，Scheduler_OFF |
| 优化 | AdamW，lr=5e−4，betas=(.9,.999)，eps=1e−6，weight decay=0，foreach=False，clip=5 |
| Best | 最大未舍入 Dev W-F1，随后最小硬 CE，随后最早 epoch。ACC 与 W-F1 取同个 Best |
| V1 参照 | E11，695/980，ACC 0.7091836734693877，W-F1 0.7059162689688828 |
| 晋级 | STRONG_GO 为 ΔACC≥1.0 pp 且 ΔW-F1≥0.5 pp。GO 为两项均≥0.5 pp。REVIEW 为两项正但不足 GO，或一项≥0.5 pp 且另一项持平。其余有效结果 STOP。身份失效 INVALID |

Protocol A 是唯一首筛。Protocol B 的用途为诊断和机理复核。档案已有的 OOF 条件边际统计保留为固定 V1 的事后证据。来自 GPT 的 `910/4630`、救错 747、保对 163 是本轮的研究输入，无候选训练结论。V1 保持冻结，R01-R 和 R02-CS 保持 STOP_PRESERVE。Test HOLD。参照 CE 单项、Protocol B 候选和多 seed 属于将来独立审批。
