# MERC DESIGN_003 P2 A1 R2 运行手册

## 本地 CPU 验收

在当前 MULTIDAG 工作区用已登记的 `m3ed_mmgcn` 环境运行。验收脚本自动生成唯一合成批次名。

```powershell
python scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE) { throw 'workstream guard failed' }
conda run -n m3ed_mmgcn python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/design003_p2
if ($LASTEXITCODE) { throw 'P2 tests failed' }
$evidence = 'tmp/design003_p2/check_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
conda run -n m3ed_mmgcn python -B -m tests.models.multidag_cl.design003_p2.exercise_cli $evidence
if ($LASTEXITCODE) { throw 'CLI exercise failed' }
```

## 审核后手动同步

本阶段需要用户和 GPT 审核。Windows 只暂存 `REQUIRED_MODIFIED_FILES.txt` 中的文件。

```powershell
$paths = @(Get-Content -LiteralPath 'docs/research/design003_p2/REQUIRED_MODIFIED_FILES.txt')
if (git --no-optional-locks diff --cached --name-only) { throw 'unexpected staged changes' }
git add -- $paths
if ($LASTEXITCODE) { throw 'explicit staging failed' }
if (Compare-Object ($paths | Sort-Object) ((git diff --cached --name-only) | Sort-Object)) { throw 'staged file list differs' }
git diff --cached --check
if ($LASTEXITCODE) { throw 'cached diff check failed' }
git --no-pager diff --cached --stat
```

检查 staged 内容后由用户手动提交并记录完整 SHA，再手动推送 `git push origin HEAD:refs/heads/feat/multidag-cl-paper-reimplementation`。下面在 Ubuntu 上确认该 SHA 和部署目标。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
git --no-optional-locks status --short || exit 1
git fetch origin refs/heads/feat/multidag-cl-paper-reimplementation || exit 1
fetched=$(git rev-parse FETCH_HEAD) || exit 1
git --no-pager diff --name-status HEAD.."$fetched" || exit 1
read -r -p '已审核的候选完整 HEAD: ' approved
test "$approved" = "$fetched" || exit 1
git merge --ff-only "$approved" || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
python -B -m scripts.workflows.benchmarks.run_merc_design003_p2 plan || exit 1
```

## 获准后执行真实预检

CLI 默认使用项目规定的投影、原 seed100、五种子、E1 和 Fusion 路径。源文件 SHA、三个部署长度的 P/P2 资源证据与实际 Train/Dev sampler 将随回执保存。工具从已认证投影选取训练成本最大的真实采样批次执行 FP32 前后向，optimizer updates 必须为 0。预检回执需要独立审核。若失败，保留批次并查阅 `preflight.log` 与 `manifests/batches/<batch>/`。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design003_p2
record=tmp/merc_design003_p2_active.txt
read -r -p '已审核并同步的候选完整 HEAD: ' approved
test "$(git rev-parse HEAD)" = "$approved" || exit 1
day=$(TZ=Asia/Shanghai date +%Y%m%d) || exit 1
batch=design003_p2_a1_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
mkdir -p tmp || exit 1
(set -o noclobber; printf '%s %s %s\n' "$day" "$batch" "$approved" >"$record") || exit 1
group="outputs/$day/merc_design003_p2_a1"
logs="$group/logs/launcher/$batch"
mkdir -p "$logs" || exit 1
python -B -m "$wf" preflight --date "$day" --batch-id "$batch" --approved-head "$approved" 2>&1 | tee "$logs/preflight.log"
rc=("${PIPESTATUS[@]}")
test "${rc[0]}" -eq 0 && test "${rc[1]}" -eq 0 || exit 1
sha256sum "$group/manifests/batches/$batch/preflight.json" || exit 1
python -B -m "$wf" status --date "$day" --batch-id "$batch" || exit 1
```

## 审核回执后的训练、恢复与回传

以下初始化可在重连时直接复用。回执 SHA 取自审核确认。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design003_p2
read -r day batch approved < tmp/merc_design003_p2_active.txt || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
group="outputs/$day/merc_design003_p2_a1"
logs="$group/logs/launcher/$batch"
read -r -p '已审核的预检 SHA256: ' receipt
test "$(sha256sum "$group/manifests/batches/$batch/preflight.json" | cut -d' ' -f1)" = "$receipt" || exit 1
keys=(--date "$day" --batch-id "$batch")
approved_args=("${keys[@]}" --approved-head "$approved" --preflight-sha "$receipt")
python -B -m "$wf" status "${keys[@]}" || exit 1
```

首次运行要求 `READY`。续训需要 `TRAINING_INTERRUPTED` 或异常退出后的 `TRAINING`。分析恢复需要五臂均为 `COMPLETE`。根据实际状态运行下面对应的一组命令。

```bash
# 首次启动
test ! -e "$logs/train.log" || exit 1
nohup python -B -m "$wf" run "${approved_args[@]}" >"$logs/train.log" 2>&1 &
printf '%s\n' "$!" >"$logs/train.pid"
```

```bash
# 续训
nohup python -B -m "$wf" resume-training "${approved_args[@]}" >>"$logs/resume-training.log" 2>&1 &
ps -p "$!" -o pid,args
```

```bash
# 恢复分析
nohup python -B -m "$wf" resume-analysis "${approved_args[@]}" >>"$logs/resume-analysis.log" 2>&1 &
ps -p "$!" -o pid,args
```

```bash
python -B -m "$wf" status "${keys[@]}" || exit 1
archive="$group/analysis/batches/$batch.tar.gz"
python -B -m "$wf" collect "${keys[@]}" || exit 1
python -B -m "$wf" verify "$archive" || exit 1
sha256sum "$archive" || exit 1
```

在 Windows 拉取该批次轻量包。SSH 登录名使用本机已配置的别名，也可输入用户名与主机。

```powershell
$ssh = Read-Host 'Ubuntu SSH 登录名或别名'
$remoteRoot = "$($ssh):research_lh/m3ed_mmgcn_clean"
$record = (ssh $ssh 'cat ~/research_lh/m3ed_mmgcn_clean/tmp/merc_design003_p2_active.txt')
if ($LASTEXITCODE -or $record -notmatch '^(\d{8}) (design003_p2_a1_\d{8}_\d{6}) [a-f0-9]{40}$') { throw 'invalid remote batch record' }
$day = $Matches[1]
$batch = $Matches[2]
$rel = "outputs/$day/merc_design003_p2_a1/analysis/batches/$batch.tar.gz"
$sha = Read-Host 'Ubuntu collect/verify 确认的归档 SHA256'
$out = "tmp/design003_p2_return/$batch"
if (Test-Path -LiteralPath $out) { throw 'local return directory already exists' }
New-Item -ItemType Directory -Path $out | Out-Null
$localArchive = "$out/$batch.tar.gz"
scp "$remoteRoot/$rel" $localArchive
if ($LASTEXITCODE) { throw 'SCP failed' }
if ((Get-FileHash -LiteralPath $localArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $sha) { throw 'download hash differs' }
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_design003_p2 verify $localArchive --redraw-dir "$out/redraw"
if ($LASTEXITCODE) { throw 'archive verification failed' }
```
