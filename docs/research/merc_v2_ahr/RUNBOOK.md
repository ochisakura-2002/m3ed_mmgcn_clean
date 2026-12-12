# S00 本地复核手册

本任务已停止。下列为已执行范围的复现说明，不是 S01 授权。工作树中的路径均为仓库相对路径。使用已存在的 m3ed_mmgcn 环境，Windows PowerShell 在仓库根执行。首次执行前核对 HEAD、工作树、分支、保护表及本包 SHA。不要在原归档目录重复写入。CALENDAR.log 逐项存了本次实际命令、输出和返回码，CLI_HELP.txt 是直接调用的帮助。

```powershell
$env:GIT_OPTIONAL_LOCKS = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE -ne 0) { throw 'workstream' }
$py = Join-Path (Split-Path (Get-Command python).Source) 'envs/m3ed_mmgcn/python.exe'
& $py -B -m pytest -v -s --tb=short -p no:cacheprovider tests/models/multidag_cl/v2_ahr
& $py -B -m scripts.workflows.benchmarks.run_merc_v2_ahr --help
```

若 shell 已激活目标解释器，直接用其 python.exe。仓库内模块通过 -m 调用。临时输出限定于 tmp/MERC-AHR-S00-01/batches 下的新批号。所有正式入口默认拒绝。合成预检仅产生身份与采样描述符和简短 JSON。下列示例使用新的 tiny 批号，原日历用 calendar。每段须单独检查退出码和 JSON，阶段授权参数不跨用。

```powershell
$module = 'scripts.workflows.benchmarks.run_merc_v2_ahr'
$opts = @('--synthetic','--arm','AHR','--profile','tiny','--batch-id','reviewtiny01')
& $py -B -m $module plan @opts
$pre = & $py -B -m $module preflight @opts --authorize preflight
if ($LASTEXITCODE -ne 0) { throw 'preflight' }
$receipt = ($pre | ConvertFrom-Json).receipt
$pre
```

```powershell
$log = & $py -B -m $module run @opts --receipt $receipt --authorize training
if ($LASTEXITCODE -ne 0) { throw 'run' }
$commit = ($log | Select-Object -Last 1 | ConvertFrom-Json)
if ($commit.status -ne 'COMMITTED') { throw 'incomplete' }
$result = $commit.result_sha
& $py -B -m $module status @opts
```

```powershell
$proof = @('--receipt',$receipt,'--result-sha',$result)
& $py -B -m $module analyze @opts @proof --authorize analysis
if ($LASTEXITCODE -ne 0) { throw 'analysis' }
& $py -B -m $module collect @opts @proof
if ($LASTEXITCODE -ne 0) { throw 'collect' }
& $py -B -m $module verify @opts @proof
if ($LASTEXITCODE -ne 0) { throw 'verify' }
& $py -B -m $module replot @opts @proof --authorize analysis
```

## 受控失败

1. status 仅读状态，无 batch 则 ABSENT。preflight 已存在拒绝。run 须持对应 receipt，拒绝脏目录、同批复跑、身份变化或锁冲突。已有 .lock 或提交文件与日志不一致时停止，不自动删锁或覆盖。错误事件写 failure-*.json，参数解析或抢锁前的拒绝留在调用端 stderr。新任务应另立批号，保留失败证据。
2. 已确认同一受信合成事务、完整 epoch、恢复预算和独立保留的日志 SHA 后，训练恢复使用 `& $py -B -m $module resume-training @opts --receipt $receipt --resume-sha $trustedJournalSha --authorize training`。不得只依赖未知来源状态文件的自报 SHA。已提交结果禁止恢复训练。最近一轮之后已执行未提交的更新列入 rollbacks，重放仍耗费实际预算。受控批间及轮末恢复已测。断电恰在 optimizer.step 与日志落盘之间、遗留独占锁、Last 与日志跨文件提交间隙等情况不自动认定安全，须先审计，不得猜测成本。
3. 已提交 result 且分析失败后，同一 proof 用 `& $py -B -m $module resume-analysis @opts @proof --authorize analysis`。从结果重算，新增更新 0。临时目录唯一，正式分析不可覆盖。collect 返回原已验证归档引用，replot 另建目录，重复拒绝。分析重放没有模型前向。只允许本地可信合成事务的原生序列化格式。
4. 主日历合成归档见包内 evidence/synthetic_calendar.zip，可只读解压核对，不包含 .pt。主工作树的临时 checkpoint 不在 Git 和交接包内。校验分两层，先按根 SHA256SUMS 验全部交付，再按子 ZIP 的 SHA256SUMS 与 manifest.json 验分析产物。独立数值门见 RECHECK.md，预期返回 2，不能只用 pytest 成功代表在线过门。

## 后续另批边界

S01 未授权。本入口没有真实动作开关，不能把 CPU 合成 receipt 作为真实凭证。待数值问题裁决、用户手动同步批准的源摘要且另批后，才可在 Ubuntu 独立核 MULTIDAG、提交与批准变更闭包、151 项 LF 和 RAW、历史完整归档、Best/Last/deploy、初始化、逐步随机与采样、端点、唯一三件 Train/Dev 投影。登记摘要见 INPUTS.csv。H01→H02 为 CHAIN04 顺序，历史配对加载器则 H02 在前。按版本限制成员、大小和摘要，拒绝路径变形、缺失、重复、额外项，先核验再加载。禁止扫描同级数据或混合 split。未通过就 HOLD，不准用行数替代身份或将 Windows 归一化结果充作 RAW。

预检需独立只读授权，禁止真实更新，真实前向亦需明确范围。目标 Python 3.9.25，torch 2.6.0+cu118，CUDA 11.8，V100-PCIE 16GB，threads=24，设备 0，CUBLAS_WORKSPACE_CONFIG=:4096:8。清除本轮进程的单线程覆盖，核驱动、确定性和 TF32。先未折叠合成满长批测峰值，显存余量至少 1 GiB，空间预估加 20%。效率按 GPT_REVIEW.md 的配对设计。分别签发 descriptor、preflight、reference、rng_tape、resource_probe 五件。未来成功预检对外仅需状态、批号及 descriptor 摘要等简短 JSON。不能自动进入真实训练或分析。

正式与分析授权分别签发，当前均无。未来按 outputs/<启动日>/merc_v2_ahr 下 runs、logs、manifests、review、reports、analysis 隔离各批。首筛只允许 AHR/100，原历史免跑 V1 前提不变。需要另行实现并审查真实数据接入层和正式入口。禁止修改 S00 合成身份以冒充正式任务。
