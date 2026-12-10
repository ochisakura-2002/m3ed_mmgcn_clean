# 本地验收及执行路径覆盖

Windows m3ed_mmgcn，Python 3.9.25，Torch 2.6.0+cpu。采用真实 V1 维数、L0 和模型，合成 4 Session、8 个演员、26 段对话、203 条话语。验收过程中使用合成短网格 1–5。正式网格只用于设计、选择单测和预算计划。

| 实际路径 | 合同 | 实测 |
| --- | --- | --- |
| help、plan、配置 | 五个正式点、四折、12 配置、六轨迹、1500 上限 | PASS |
| split-preflight | 保留 ID/演员/说话人/顺序，32 个隔离角色，拒绝非法 Session/重复 ID/Test | PASS，CPU 合成 |
| run-inner、lock-budget | 六条共享训练，60 项视图/候选评分、20 项 pooled，W-F1/NLL/更新数决胜，锁不可静默覆盖 | PASS，b04 与 b05 |
| run-outer-fit、evaluate-and-diagnose | 必须先有锁且全部四折拟合，固定权重，七视图均对齐 | PASS。b05 中两次提前外评均失败 |
| resume、status | 第 3 步停止，跨进程恢复至六内四外完整 | PASS，b04。两批的 OOF 和干预逐行 logits 完全一致 |
| 共享等价 / 断点 | 有验证插入与训练隔离路径比较每个网格权重、最终优化器、训练日志中 RNG、恢复 RNG | 5 项专项覆盖。模型/optimizer/RNG 同环境逐张量或逐值一致 |
| 历史、可用性 | 四层三项与 FP64 参考、padding、单话语、首说话、前缀、未来、原生模态清零 | PASS。测试含重编号局部槽和负例 |
| collect、verify | SHA 文件回读、预算与 checkpoint、整表覆盖及指标复算、篡改拒绝 | PASS，203 条 OOF、1421 条配对记录，两个包均可读。损坏预测表被 SHA 检查拒绝 |
| 冻结回归 | 专项、原投影、G3 budget、DESIGN_003 模型 | 45 passed |
| 候选快照 | HEAD 的 git archive 套用新增源码、配置和专项测试 | 实际 help、plan、专项 5 passed。独立树未使用原工作区 dirty 文件 |
| 安全分支 | 非法 Test 入口、身份/权重篡改、缺拟合、manifest 唯一 | PASS，合成与静态 |
| 正式 split / gpu-preflight | 真实投影、V1 历史归档、Ubuntu、V100 | REMOTE_REQUIRED。实际真实人口统计、资源和 CUDA 数值未运行 |
| 真实外评或诊断 | 四折重拟合、4830 OOF、33810 诊断行 | NOT_RUN。正式训练和真实推理未授权 |

合成 FP32 与参考的最大层内绝对槽误差为 5.18e−7，当前项读出最大 1.38e−6，重组表示 1.20e−6，FULL logits 7.46e−8。FULL 重组和三条历史干预与独立参考各 0 个 argmax 差异。原生 availability 与等价显式掩码输出完全相同。七条路径在未来扰动下前缀 logits 变化为 0。单独裁剪前缀的最大误差为 1.05e−7。断言采用 atol=8e−6 / rtol=3e−5。模型数值只针对 CPU 合成资格。Windows CPU seed100 的模型张量 SHA 与历史 Ubuntu seed100 不同，正式 V100 初始化/首更新 RNG 的历史认证保留。

首次执行发现三处实现错误并修复：短合成人口不足原 CL_OFF 的 7 个 bucket，CLI 的目录属性与方法同名，Windows 默认 CRLF 导致归档校验失败。未来说话人扰动也改为在既有合法 ID 间置换。b04 和 b05 在修复后的最终源码上执行。原投影和 G3 的回归依赖临时目录，Windows 沙箱拒绝 Python 以 0700 创建的临时目录。回归仅在测试进程中将临时目录定位到任务 scratch 并用正常目录创建函数，未修改冻结生产代码或系统权限。

合成两批共用同一科学规则，内训各 30 次，外层合成选点 2/5/5/4、共 16 次。合成分数、预算或诊断方向不能作为真实研究结果。具体归档回执和检查日志位于本任务交接包 evidence 目录。
