# 工作树、证据与预算边界

## 只读身份

- MULTIDAG guard 开始、结束均通过。当前分支 feat/multidag-cl-paper-reimplementation，HEAD `15c3b5672f562f16e53b3703322d8a106cb3fc77`。remote 与 push 指向登记仓库，未连接远端。没有 add、commit、stash、切换、pull、push、索引修改或源码迁移。
- 审批源 MERC-ASTRA-TOPLEVEL-001_HANDOFF.zip 的原始 SHA256 为 `24cc83fbfc04656dd41cebdca4b94e8297ad093f2feb54f02d5e08c38cdba486`，内部校验表 SHA256 为 `a86b1922feb7681422a966e3745bf9362e06e2d9ab54eb083686c37e71e61662`。核验 17/17。仅引用身份。新指令优先，执行人为 Astra，范围止于 S00。
- 旧 SOURCE_MANIFEST.json 相对路径见 FREEZE_CHECK.csv。原 151 项采用 LF 规则，151 项相符，其中 145 项本地 RAW 也相符，另 6 项分别记双摘要。清单文件另有独立 RAW 要求。Windows 30519 字节、647 处 CRLF，原始 SHA256 为 `1e0509f7cdeebb0f26b90fccfd9e7e182a4cd501931e5c990a4526a60f7b02dd`。仅诊断时 LF 化为 29872 字节，SHA256 为 `f9a9f1ce0eb93ebd14346b61a47063ae0c006745df9ad127ba1737469ae52352`，等于登记 RAW 值。正式 RAW 判失败。本机合成可枚举进行诊断，freeze() 默认保持严格 RAW 拒绝。未重写原清单。
- 使用原 verify_frozen_source 复核 G4 `aa4fa63d75cc4651e18d7f27315a6c4a624e4783` 相对路径和 blob。73 项保护通过，两个既有 DESIGN_003 隔离文件另列。F0_CHECK.json 包含完整路径范围、排除与库存摘要。IMPORT_CLOSURE.json 记独立审计进程实际导入的 143 个本仓库 Python 文件，全部落在冻结源码或本轮源文件内。该表不代表所有可能的动态导入。V1、F0、原配置、TrackCore 和原 runtime 未改。R06 未打开、未导入、未修复。既往统计据 GPT 补充沿用，未访问诊断人口复跑。
- INPUTS.csv H01–H21 只抄录父合同登记摘要。完整权重、历史归档与真实投影本轮没有读取认证，均以 ASSET_UNAVAILABLE / REMOTE_REQUIRED 处理。合成 fixture v1 仅演练封闭成员、嵌套摘要、身份及拒绝分支，不实现真实历史包装载。真实预检与首筛仍独立阻断。

## 文件边界

REQUIRED_MODIFIED_FILES.txt 是可审查的仓库白名单，SOURCE_CHANGES.csv 给出 13 个实现、配置及测试文件的用途、行数和两种摘要。审核文档及小型文本回执均在 docs/research/merc_v2_ahr 下，在 ZIP 中平铺于根以便直接审阅。补丁位于 patches/，只针对从空文件起新增的本轮内容。GIT_WHITELIST.txt 是逐文件拟议清单，无需暂存。临时批、补丁副本、ZIP 均不属于 Git 白名单。

git diff --stat 原样记录在 DIFF_STAT.txt。开始和结束均为既有 9 文件、375 插入、40 删除，暂存区均空。UNRELATED_DIRTY_FILES.txt 是开始时 71 个可见无关状态条目，按 Git normal 模式包含聚合目录。结束核对排除本轮新增路径后条目一致。既有 .pytest_cache 等历史目录可见性告警与 LF/CRLF 提示未通过权限变更消除。这是范围检查，不宣称对无关文件逐字节认证。所有本轮源码均是新文件，原 diff 统计不含 untracked 新增。

## 成本口径

真实更新、真实前向、真实 checkpoint、远端、GPU 小时、自动 Git 写、下载和 Test 五项均为 0。S00 没有可动用的正式预算，剩余授权为 0。合成计数基于实际 optimizer.step。307=294 个完成 epoch 的更新+10 个独立单步+3 个回滚弃步。重放 3 个包含在完成轮里，不重复累计。开发阶段旧 AHR 错误恢复曾执行到 E3，6 个完成轮内步骤未形成合格结果，已算入 294。测试负例专属损坏副本均不复用。全部合成训练目标曝光 11580，含失败、重放和首步，不把无更新诊断算作训练。主日历占 210 步、8550 曝光。CPU 按分段 wall time 记账，未测进程 CPU 计费时长，重叠任务不能直接相加。无合成收益或真实功效推断。
