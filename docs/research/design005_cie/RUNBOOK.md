# DESIGN_005 CIE 运行手册

所有命令由工作区根目录执行。实施阶段允许 Windows CPU 合成验证。Ubuntu 同步、真实预检和正式训练各自使用用户后续批准的身份。

## Windows 合成验收

```powershell
$wf = 'scripts.workflows.benchmarks.run_merc_design005_cie'
python scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE) { throw 'workstream guard failed' }
conda run -n m3ed_mmgcn python -B -m $wf plan
if ($LASTEXITCODE) { throw 'plan failed' }
conda run -n m3ed_mmgcn python -B -m $wf source-manifest
if ($LASTEXITCODE) { throw 'source identity failed' }
conda run -n m3ed_mmgcn python -B -m $wf history-check
if ($LASTEXITCODE) { throw 'history identity check failed' }
conda run -n m3ed_mmgcn python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/design005_cie
if ($LASTEXITCODE) { throw 'CIE tests failed' }
$day = Get-Date -Format yyyyMMdd
$batch = 'cie_cpu_' + (Get-Date -Format yyyyMMdd_HHmmss)
conda run -n m3ed_mmgcn python -B -m $wf smoke --date $day --batch-id $batch --epochs 2
if ($LASTEXITCODE) { throw 'synthetic training or analysis failed' }
conda run -n m3ed_mmgcn python -B -m $wf collect --mode synthetic --date $day --batch-id $batch
if ($LASTEXITCODE) { throw 'synthetic archive verification failed' }
```

合成产物位于 `tmp/design005_cie/<日期>/merc_design005_cie_cpu/`。故障演练的 `smoke --pause-after 1` 产生 TRAINING_INTERRUPTED，`resume-training --mode synthetic` 从原批次恢复。`--pause-analysis` 可用于合成 smoke 或续训，随后用 `resume-analysis --mode synthetic` 测试分析恢复。

## 用户审核后同步

Windows 仅暂存文件清单中的路径。检查暂存清单与增量后，由用户执行 commit/push。

```powershell
if (git diff --cached --name-only) { throw 'index must be empty before staging reviewed CIE files' }
$files = @(Get-Content -LiteralPath 'docs/research/design005_cie/REQUIRED_MODIFIED_FILES.txt')
git add -- $files
if ($LASTEXITCODE) { throw 'staging failed' }
git diff --cached --check
if ($LASTEXITCODE) { throw 'staged patch check failed' }
if (Compare-Object ($files | Sort-Object) (git diff --cached --name-only | Sort-Object)) { throw 'staged scope differs' }
git --no-pager diff --cached --stat
```

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
python scripts/dev/check_workstream.py multidag || exit 1
read -r -p '已审核候选完整 SHA: ' approved
[[ "$approved" =~ ^[0-9a-f]{40}$ ]] || exit 1
test -z "$(git diff --cached --name-only)" || exit 1
git fetch origin refs/heads/feat/multidag-cl-paper-reimplementation || exit 1
git merge-base --is-ancestor "$approved" FETCH_HEAD || exit 1
git --no-pager diff --name-status HEAD "$approved" || exit 1
# 查看上一步路径清单，确认属于已审核增量后执行。
git merge --ff-only "$approved" || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
python scripts/dev/check_workstream.py multidag || exit 1
```

## 获批后执行真实预检

预检默认读取合同中的 P 原始和配对归档、Fusion 归档及相对路径 `../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1`。预检须在认证 V100 环境执行，回执保留资源测量和零优化器更新。进程环境沿用历史认证配置。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design005_cie
read -r -p '已审核并同步的候选完整 HEAD: ' approved
[[ "$approved" =~ ^[0-9a-f]{40}$ ]] && test "$(git rev-parse HEAD)" = "$approved" || exit 1
python -B -m "$wf" source-manifest --approved-head "$approved" || exit 1
day=$(TZ=Asia/Shanghai date +%Y%m%d) || exit 1
batch=design005_cie_s100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
mkdir -p tmp || exit 1
(set -o noclobber; printf '%s %s %s\n' "$day" "$batch" "$approved" > tmp/merc_design005_cie_active.txt) || exit 1
group="outputs/$day/merc_design005_cie"
logs="$group/logs/launcher/$batch"
mkdir -p "$logs" || exit 1
python -B -m "$wf" preflight --date "$day" --batch-id "$batch" --approved-head "$approved" 2>&1 | tee "$logs/preflight.log"
rc=("${PIPESTATUS[@]}")
test "${rc[0]}" -eq 0 && test "${rc[1]}" -eq 0 || exit 1
sha256sum "$group/manifests/batches/$batch/preflight.json" || exit 1
python -B -m "$wf" status --date "$day" --batch-id "$batch" || exit 1
```

成功条件为状态 READY、回执 PASS、范围 CUDA_FORMAL、实际更新 0，且 HEAD、源码、真实 P 资产、Train/Dev 投影、采样、E0、因果及 V100 资源均已绑定。返回回执 SHA256、`preflight.json` 与日志供审核。P 身份失败时保留现场并回审。失败批次仍保留描述符及证据，新的批次需明确创建。

## 获批后启动或恢复

下列首段从持久文件读取批次，适用于重连。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design005_cie
read -r day batch approved < tmp/merc_design005_cie_active.txt || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
group="outputs/$day/merc_design005_cie"
logs="$group/logs/launcher/$batch"
read -r -p '已审核的预检 SHA256: ' receipt
receipt_info=$(sha256sum "$group/manifests/batches/$batch/preflight.json") || exit 1
test "${receipt_info%% *}" = "$receipt" || exit 1
keys=(--date "$day" --batch-id "$batch")
approved_args=("${keys[@]}" --approved-head "$approved" --preflight-sha "$receipt")
python -B -m "$wf" status "${keys[@]}" || exit 1
```

首次启动要求 READY。先核对正在运行的进程及设备，按实际状态选择后面的单组命令。每次启动由同批锁及任务 CUDA 锁保护，训练前复核可用显存。

```bash
ps -eo pid,args | grep -F "$batch"
nvidia-smi
test ! -e "$logs/train.log" || exit 1
nohup python -B -m "$wf" run "${approved_args[@]}" >"$logs/train.log" 2>&1 &
printf '%s\n' "$!" >"$logs/train.pid"
tail -n 40 "$logs/train.log"
```

进程已退出，状态 TRAINING 或 TRAINING_INTERRUPTED 时恢复训练。

```bash
nohup python -B -m "$wf" resume-training "${approved_args[@]}" >>"$logs/resume-training.log" 2>&1 &
ps -p "$!" -o pid,args
```

状态 TRAINING_COMPLETE、ANALYSIS 或 ANALYSIS_INTERRUPTED 时恢复归档。TRAINING_INVALID 需回审。

```bash
nohup python -B -m "$wf" resume-analysis "${approved_args[@]}" >>"$logs/resume-analysis.log" 2>&1 &
ps -p "$!" -o pid,args
```

状态 PUBLISHED 后收集。

```bash
python -B -m "$wf" status "${keys[@]}" || exit 1
python -B -m "$wf" collect "${keys[@]}" || exit 1
archive="$group/analysis/batches/$batch.tar.gz"
python -B -m "$wf" verify "$archive" || exit 1
sha256sum "$archive" || exit 1
```

Windows 下载和复读。

```powershell
$wf = 'scripts.workflows.benchmarks.run_merc_design005_cie'
$ssh = Read-Host 'Ubuntu SSH 登录名或别名'
$record = ssh $ssh 'cat ~/research_lh/m3ed_mmgcn_clean/tmp/merc_design005_cie_active.txt'
if ($LASTEXITCODE -or $record -notmatch '^(\d{8}) (design005_cie_s100_\d{8}_\d{6}) [a-f0-9]{40}$') { throw 'invalid batch record' }
$day = $Matches[1]
$batch = $Matches[2]
$sha = Read-Host 'Ubuntu collect 确认的归档 SHA256'
$folder = "tmp/design005_cie/returns/$batch"
if (Test-Path -LiteralPath $folder) { throw 'local return already exists' }
New-Item -ItemType Directory -Path $folder | Out-Null
$archive = "$folder/$batch.tar.gz"
$remote = "${ssh}:research_lh/m3ed_mmgcn_clean/outputs/$day/merc_design005_cie/analysis/batches/$batch.tar.gz"
scp $remote $archive
if ($LASTEXITCODE) { throw 'SCP failed' }
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $sha) { throw 'archive SHA differs' }
conda run -n m3ed_mmgcn python -B -m $wf verify $archive --redraw-dir "$folder/redraw"
if ($LASTEXITCODE) { throw 'archive verification failed' }
```
