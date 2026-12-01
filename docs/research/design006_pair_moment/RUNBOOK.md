# DESIGN_006 PM-TRE 运行手册

当前阶段为本地实施审核。Windows 命令可复跑本轮验收。同步和真实预检仅在用户完成相应授权后执行。正式启动命令由 GPT 审核预检 SHA256 后按实际批次给出。

## Windows CPU 合成验收

从 MULTIDAG 工作区根目录运行。

```powershell
$wf = 'scripts.workflows.benchmarks.run_merc_design006_pair_moment'
python scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE -ne 0) { throw 'workstream guard failed' }
foreach ($action in @('plan', 'source-manifest', 'history-check')) {
    conda run -n m3ed_mmgcn python -B -m $wf $action
    if ($LASTEXITCODE -ne 0) { throw "$action failed" }
}
conda run -n m3ed_mmgcn python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/design006_pair_moment
if ($LASTEXITCODE -ne 0) { throw 'PM tests failed' }
$day = Get-Date -Format yyyyMMdd
$batch = 'pm_cpu_' + [guid]::NewGuid().ToString('N').Substring(0,12)
conda run -n m3ed_mmgcn python -B -m $wf smoke --date $day --batch-id $batch --epochs 2
if ($LASTEXITCODE -ne 0) { throw 'PM smoke failed' }
conda run -n m3ed_mmgcn python -B -m $wf collect --mode synthetic --date $day --batch-id $batch
if ($LASTEXITCODE -ne 0) { throw 'PM collect failed' }
$archive = "tmp/design006_pair_moment/$day/merc_design006_pair_moment_cpu/analysis/batches/$batch.tar.gz"
conda run -n m3ed_mmgcn python -B -m $wf verify $archive
if ($LASTEXITCODE -ne 0) { throw 'PM verify failed' }
```

要单独复跑 Windows 续训路径，在同一 PowerShell 会话执行。

```powershell
$batch = 'pm_resume_' + [guid]::NewGuid().ToString('N').Substring(0,12)
conda run -n m3ed_mmgcn python -B -m $wf smoke --date $day --batch-id $batch --epochs 2 --pause-after 1
if ($LASTEXITCODE -ne 0) { throw 'PM pause fixture failed' }
conda run -n m3ed_mmgcn python -B -m $wf resume-training --mode synthetic --date $day --batch-id $batch
if ($LASTEXITCODE -ne 0) { throw 'PM resume failed' }
conda run -n m3ed_mmgcn python -B -m $wf collect --mode synthetic --date $day --batch-id $batch
if ($LASTEXITCODE -ne 0) { throw 'PM collect failed' }
```

## 用户获批后手动同步

Windows 按审核 ZIP 中的路径清单暂存。下列命令在核对暂存增量后结束，由用户核对输出并手动提交和推送。提交完成后用 `git rev-parse HEAD` 取得完整 SHA，将该批准 SHA 作为一行纯文本传入 Ubuntu 工作区的 `tmp/merc_design006_pm_approved_head.txt`。使用用户已有的文件传输方式。

```powershell
python scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE -ne 0) { throw 'workstream guard failed' }
if (git diff --cached --name-only) { throw 'index must be empty' }
$files = @(Get-Content -LiteralPath 'docs/research/design006_pair_moment/REQUIRED_MODIFIED_FILES.txt')
git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'staging failed' }
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'staged patch check failed' }
if (Compare-Object ($files | Sort-Object) (git diff --cached --name-only | Sort-Object)) { throw 'staged file scope differs' }
git --no-pager diff --cached --stat
```

在 Ubuntu 已放置批准 SHA 文件后运行。第一段检查待合入的提交及文件，人工核对后执行第二段。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
approved=$(tr -d '\r\n' < tmp/merc_design006_pm_approved_head.txt) || exit 1
[[ "$approved" =~ ^[0-9a-f]{40}$ ]] || exit 1
test -z "$(git diff --cached --name-only)" || exit 1
git fetch origin refs/heads/feat/multidag-cl-paper-reimplementation || exit 1
git merge-base --is-ancestor "$approved" FETCH_HEAD || exit 1
git merge-base --is-ancestor HEAD "$approved" || exit 1
git --no-pager log --oneline HEAD.."$approved" || exit 1
git --no-pager diff --name-status HEAD "$approved" || exit 1
```

```bash
git merge --ff-only "$approved" || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
```

## 获批后执行真实预检

从 Ubuntu 工作区根目录执行。使用历史认证的线程和 MKL 环境。S100 的两个 P 归档和 Fusion 归档必须通过历史桥接认证。数据源为合同中的 Train/Dev-only 投影。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design006_pair_moment
approved=$(tr -d '\r\n' < tmp/merc_design006_pm_approved_head.txt) || exit 1
[[ "$approved" =~ ^[0-9a-f]{40}$ ]] && test "$(git rev-parse HEAD)" = "$approved" || exit 1
day=$(TZ=Asia/Shanghai date +%Y%m%d) || exit 1
batch=design006_pm_s100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
group="outputs/$day/merc_design006_pair_moment"
logs="$group/logs/launcher/$batch"
mkdir -p "$logs" tmp || exit 1
(set -o noclobber; printf '%s %s %s\n' "$day" "$batch" "$approved" > tmp/merc_design006_pm_active.txt) || exit 1
python -B -m "$wf" source-manifest --approved-head "$approved" >"$logs/source-manifest.log" 2>&1 || exit 1
python -B -m "$wf" history-check >"$logs/history-check.json" || exit 1
python -B -m "$wf" preflight --date "$day" --batch-id "$batch" --approved-head "$approved" 2>&1 | tee "$logs/preflight.log"
codes=("${PIPESTATUS[@]}")
test "${codes[0]}" -eq 0 && test "${codes[1]}" -eq 0 || exit 1
receipt="$group/manifests/batches/$batch/preflight.json"
sha256sum "$receipt" || exit 1
python -B -m "$wf" status --date "$day" --batch-id "$batch" || exit 1
```

将 `preflight.json`、SHA256、`preflight.log` 和实际状态一起回传。审核条件包括 READY、PASS、CUDA_FORMAL、0 次 optimizer 更新、历史证书与 P 初值及 tape、PM 共有子集、资源和因果检查。预检失败时保留 `failed_attempt_*.json`、已有状态和日志。新的预检批次由用户重新批准后创建。

## 重连、恢复和收集

正式训练获批后，启动和恢复使用同一批准的预检 SHA。重连时下列命令读取持久记录，状态读取无需预检 SHA。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design006_pair_moment
read -r day batch approved < tmp/merc_design006_pm_active.txt || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
group="outputs/$day/merc_design006_pair_moment"
logs="$group/logs/launcher/$batch"
keys=(--date "$day" --batch-id "$batch")
python -B -m "$wf" status "${keys[@]}" || exit 1
```

训练中断且原进程已退出时使用 `resume-training`，从最后一个提交的 epoch 恢复。若中断发生在 epoch 内，当前未提交 epoch 会按原 tape 重放。TRAINING_COMPLETE、ANALYSIS 或 ANALYSIS_INTERRUPTED 使用 `resume-analysis`，保持已提交训练结果。TRAINING_INVALID 需要回审。正式恢复的完整调用参数随获批启动命令一起下发。

PUBLISHED 时执行并回传轻量归档、SHA256 和验证输出。权重保留于服务器的候选 run 目录。

```bash
python -B -m "$wf" collect "${keys[@]}" || exit 1
archive="$group/analysis/batches/$batch.tar.gz"
python -B -m "$wf" verify "$archive" || exit 1
sha256sum "$archive" || exit 1
```
