# Train-only 静态配对预检

命令 `pairing-preflight` 绑定已批准源码 HEAD、版本化 YAML、本批身份、官方投影文件和旧 R01-R 正式归档。它读取归档内 `identity.json`、`preflight.json`、`sampler_tape.json` 三个成员。外层 R01-R SHA256 是 `689b1525b702fa44c84c53df27537f5d75c2cff5e5425b3ffd36a17e96003f55`。采样带文件原字节 SHA256 是 `8cd1d1101fcacdca1e612db9245f340d0ec18f14b2211de8c4e47eb5e33ff44a`。历史 V1 登记的 `06ae2513…` 对应 JSON 结构身份。GPU 预检把已验证两种身份的 Train 采样序列作结构等值比较。

投影三个文件按既有认证常量验字节 SHA。特征 PKL 仅流式计算文件摘要。按投影证书核对 split 身份。静态工具仅解析 manifest 中 Train 行的 ID、标签、canonical 顺序和说话人。Dev 行跳过标签及其他数据字段。Session 来自 canonical 对话键，实际演员用各话语 ID 末段 F/M 与 manifest speaker 验证。对话名 F/M 描述对话 ID，模型关系计算中的说话人槽是对话内部坐标。静态工具不创建数据集、模型或优化器。

Train 按历史正式摘要的原对话顺序验证 100 段、4,830 条、固定六类、四 Session、八演员及标注序列身份。逐批核验对话序列、完整有序 utterance 键的 SHA 和有效人口。每轮完整访问 Train 一次并复核 6 个 16 段批与 1 个 4 段批。配对使用新建的研究 CPU generators，训练开始时重建生成器并逐批对比真实执行的轨迹。零实际对的批按 `SINGLE_SESSION` 或 `NO_CLASS_SPANS_SESSIONS` 记原因。有合法伙伴但受端点限额的个体单独计数。

`pairing_coverage.json` 包括逐批的类别×Session 支持、潜在无向对、理论最大和实际边数、全有效分母、有效覆盖、出入度上限、无合法伙伴数、限额舍弃数、双向与无向边、Session 对、λ 分位摘要、零配对批和短尾批。全期输出按类、Session 和两者交叉的加权覆盖、Session 对频率矩阵、唯一边及跨轮复用、逐话语真实/锚点/伙伴次数、两路 λ 加权曝光、总体权重分布及逐轮演员锚点统计。覆盖率分子为实际锚点曝光，分母为全部有效真实话语曝光。

正式放行门槛为全期 ≥70%、每类 ≥50%、四个 Train Session 各有合法边。每 Session 自身覆盖率用于报告。`BELOW_TARGET` 时退出 8，批次停于 `pairing_below_target`。资产缺失时退出 3，保留缺项；从未取得身份的本地正式覆盖标为 `NOT_RUN_LOCAL_ASSET_UNAVAILABLE`。

Windows 已复核旧 tape 的 30 轮、210 批和 144,900 次曝光。按四、三、二、一 Session 统计为 153、44、12、1 批；唯一单 Session 批为 E3 第 7 批，208 条。当前没有逐话语官方 Train manifest 和投影，无法计算真实同类覆盖。回传包只收录历史聚合核验和合成证据，真实逐话语曝光表留在将来执行静态预检的远端。 [命令与输出](RUNBOOK.md)
