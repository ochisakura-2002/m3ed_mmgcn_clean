# Protocol A 真实预检规格

状态 `REMOTE_PREFLIGHT=PENDING_APPROVAL`。本轮准备了两个入口。每步绑定 MULTIDAG guard、批准 HEAD、完整导入闭包 SHA、版本化 YAML、实验日期和批次 ID。真实预检需要显式 `--approve-real-preflight`。GPU 预检另需审批后的静态结构回执字节 SHA。之后正式训练须独立批准、当前批次 GPU 回执字节 SHA 与显式训练授权。

| 步骤 | 执行内容 |
| --- | --- |
| 历史 | 调用原 V1 original/paired5seed 认证。核验归档字节、seed100 的 A 协议、Best E11、原 980 条 Dev 比较、初始化和 210 次 Dropout/RNG 链。直接使用原 V1 配对归档内的 sampler tape |
| 投影静态 | 三个 Train/Dev-only 文件原 SHA。原 manifest 行序和 100/4,830、20/980、六类、四训练 Session 标签与 Dev 参照核验。特征 PKL 只流式哈希。静态路不创建模型、loader 或优化器 |
| Train 支持 | 由每段 canonical speaker 顺序计算严格前驱，按同一采样带逐批复核 ID、原顺序 SHA、目标人数、最大长度、支持数。按 30 轮与 210 批导出分母、支持、零支持批与零支持对话 |
| V100 环境 | 用原历史环境门禁核对 Linux、Conda、Python/Torch/CUDA、单卡 V100、24 Torch 线程、CUBLAS 和原数值标志。认证随机初始化和首更新 RNG |
| CUDA 合成 | 矩阵 FP64 历史分解、两项损失、孤立梯度和输入位置。对合成 Dense/Scan/Step 调用原部署合同。按原首批 padded 形状复现 ON/OFF 的 Dropout 签名、首更新前后 RNG 和逐位相同的主 FULL logits |
| 资源 | 用 Train 最大合法对话长度、同一组 16 段合成输入和同一模型参数。ON/OFF 各预热 2 次、测量 5 次，CUDA 同步分别计前向和反向中位数、峰值 allocated bytes、辅助位置及分解网格。探针包含反向，优化器更新为 0。另登记 AdamW 两矩状态估计、GPU 可用空间及本批工作目录可用磁盘 |
| 可见性 | 全程真实推理 0、优化器更新 0，五项 Test 计数为零。不会读取 Protocol B OOF 形成选择器/训练指标，静态支持不输出激活率。未来正式训练记录实测激活率 |

预检保留 `structure.json`、`preflight.json`、`state.json`。核验使用原 V1 两个 A 协议归档。R01-R/R02-CS 候选历史归档没有成为依赖。V100 对照、真实静态覆盖和最终候选权重的实机部署资格目前待证。
