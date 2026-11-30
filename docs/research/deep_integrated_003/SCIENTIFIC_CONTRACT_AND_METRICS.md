# DESIGN_003 科研与评价合同

Protocol A 使用固定的 IEMOCAP Train 4,830 话语 / 100 对话与 Dev 980 话语 / 20 对话。原始 T1024/A1582/V342 FP32 特征、投影 SHA、类别顺序 hap/sad/neu/ang/exc/fru 和 Test HOLD 均沿用冻结证据。因果边界从给定话语特征到当前 logits。上游特征实时可见性为 UNKNOWN。Train 与 Dev 共享 Ses04 两位演员。

| 臂 | 编码与图前输入 | 图核 | 监督 |
|---|---|---|---|
| W-Track | 128D packed 单向文本 LSTM 与两路 Linear/ReLU，按 A/V/T 拼接 | 四步 TrackCore384 | 主 CE |
| N0-Track | A96/V64/T160 与 64D 加性交互 | 四步 TrackCore384 | 主 CE + .10 T CE + .10 AV CE |
| P-Track | 同 N0 编码，改用同话语 T×A、T×V | 四步 TrackCore384 | 同 N0 |
| P-Original | 同 P-Track 编码与交互 | 四层项目原 MultiDAGLayer384 | 同 N0 |

N0/P 分别用瓶颈 A128/V96/T224 的逐话语 LayerNorm、GELU 和残差仿射，两组 LN 均为 affine，epsilon 为 1e-5。三个 64D 因子与 128→64 的 q 投影均无 bias。N0 对每对有效因子求和后除以 √2，P 对每对有效因子取 Hadamard 积。两个交互按 TA、TV 拼接，再投影并除以 √2。缺失和 padding 在保留的模态表示、因子和相应交互上置零。W 沿用 F0 对可用性的编码后掩蔽，包含原文本 LSTM 的前缀状态。

各臂图外采用严格过去全历史邻接和同/异说话人关系。Track 自边、行归一化和 .1 初始残差留在原核内部。Original 使用同层已完成的历史状态、原 concat-linear attention、same/different 变换与双 GRUCell。主头统一读取 h0…h4，按 1920→300→300→6 计算，第二次 ReLU 后调用一次 Dropout .4。正式六分类读取主头。辅助头在部署 schema 中裁剪。

CE 使用各自有效样本数。主头计入全部有效话语，T 计入 T 可见话语，AV 计入 A 与 V 同时可见话语。空辅助集合贡献零值与零梯度。辅助 T 仅依赖文本编码、文本因子、T 头。辅助 AV 仅依赖音视编码、音视因子及 AV 头。正式全可见时三项分母一致。

四臂均从随机初始化开始。N0/P 通过 CPU seed100 生成同一公共快照，Track 与 Original 的图核私有种子分别为 10000301 和 10000302。四臂共享同语义同形状的分类器后两层，固定种子 10000303。W 与 N0/P 的首分类仿射输入块语义有别。W、N0、P 的 TrackCore 同形同拓扑，采用同一 Track 种子。训练起点与逐更新 Python、NumPy、Torch CPU/CUDA RNG 摘要随档。采样带核对 F0 的人口、批次顺序和话语摘要。旧宽度的 RNG 摘要仅用于历史身份。

固定 30 epoch、每轮六批 16 对话和末批 4 对话，每臂 210 updates。AdamW 单参数组，lr 5e-4，betas (.9,.999)，eps 1e-6，weight decay 0，foreach=False，全局梯度裁剪 5。CL_OFF、FP32、无 scheduler。主硬标签 CE 和在线联合目标分别记录，Fit 在同轮固定权重上按原 Train 人口评价。

Dev Best 以未舍入的 Weighted-F1 最大、主 CE 最小、epoch 最早依次确定。Best/E30 都从各自 checkpoint 重载。评价报告 ACC、Weighted-F1、Macro-F1、UAR、逐类 P/R/F1/support、计数及按真类归一化的混淆矩阵。逐话语导出 ID、说话人、位置、标签、六类 logits 和概率，以 float64 复算 hard NLL、六类概率平方误差和 ECE10。Bootstrap 使用 2,000 次整对话簇重采样、seed7100、95% percentile。

完整法最低门槛为 Dev Weighted-F1 ≥ 70.462663%、正确数 ≥ 693/980，优先门槛为 70.962663% 且正确数不降。P-Track 相对 N0-Track 的乘积信号门槛为 0.25 pp。W 属宽度桥接对照，N0/P 具相同参数、监督和连线，交互表达与初始尺度各有差异。P-Track 与 P-Original 的差值包含整个图包。历史预测在同人口下可以做描述性配对统计，历史训练初始化和 RNG 不与新臂建立配对。p、q、图读出和梯度范数只用于机制诊断。
