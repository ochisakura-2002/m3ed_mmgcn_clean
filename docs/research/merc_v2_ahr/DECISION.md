# MERC-AHR-S00-01　GPT 工程审核入口

**工程已交付，在线数值资格 HOLD。** 申请审核该裁决和后续处理边界。本包没有签发部署通过、训练许可或下一阶段许可。

|审核项|本轮裁决|核查位置|
|---|---|---|
|范围|MULTIDAG，Astra。只做 CPU 合成与本地静态核查。V1 冻结，AHR v1 唯一主候选，V2 NOT_ESTABLISHED，R06-DCR PAUSED_UNFIXED_UNTRAINED|TASK_STATE.yaml、BUDGET.csv|
|工程|新增 2 个模型文件、1 个配置、4 个运行文件、1 个入口、1 个分析文件、4 个测试文件。OFF 原厂，SKIP、LOCAL 仅合成|仓库相对路径源码、逐文件补丁、INTERFACE_MAP.csv、SCHEMA.md|
|数学|当前锚、真实位置对角项、共享双分支、单次随机失活、原 L0。局部差分 186 项。折叠只有 FP64 数学对照|TEST_REPORT.md、NUMERICS.json|
|交易|合成 30×7 个更新。完整回读、采样和随机带复核。中断试验找到并修复 Best 与活跃状态别名问题|CALENDAR.json、CALENDAR_RECHECK.json、EPOCH_CHAIN.json、PYTEST_FINAL.log|
|在线|输出 logits / probabilities 全部逐元素过门，分类无翻转。固定当前表示时在线状态过门。包含单条编码时归一状态未过门|**ONLINE_GATE.json**、STATE_RECHECK.json、GPT_REVIEW.md|
|身份|151/151 原 LF 匹配。F0 73 项复核。Windows 清单 RAW **未过**。真实权重、训练归档、投影均未认证|FREEZE_CHECK.csv、F0_CHECK.json、INPUTS.csv、IMPORT_CLOSURE.json|
|测试与发布|39 项 pytest 通过。另设跨证据数值门，实际退出码 2，保留 HOLD。合成分析归档通过校验和重绘|CHECKS.json、RUNBOOK.md、RECHECK.md、证据目录中的合成 ZIP|

## 为什么此处停止

合成 Best 在首个 Dev 批的 Step 累计状态除以 t 后，8/122880 个坐标超过合同界限。首个异常就在输入写入层。换成同一 Dense 当前表示作定位后为 0。初值也有 7 个。05 对归一状态超界要求停止。不能以总体分类相同、原生 CHAIN04 的 required_pass、测试通过数、较小占比或固定 x 诊断取代这道门。Windows 清单 RAW 差异另立门禁。

训练、分析和论文判断彼此分开。合成指标无权触发 A1 的 GO、REVIEW、STOP 或 DCR。下一步仅等待 GPT 工程审核。没有启动 S01、访问真实投影或真实 checkpoint、写 Git、同步、下载、打开 Test。五个 Test 计数均为 0。

## 阅读与应用

先核包根 SHA256SUMS。根目录审核文档按同名文件阅读，源码保留仓库相对路径，补丁与证据分目录。补丁仅为审查副本。请勿把整个包覆盖到工作树，也不要把历史失败回执当作当前资格。冻结资产不随包分发。
