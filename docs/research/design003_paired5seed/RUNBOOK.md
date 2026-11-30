# DESIGN_003 五种子确认运行手册

Windows 只执行 CPU 合成验收。Ubuntu 同步、真实预检及训练由用户分阶段审核后执行。各阶段遇非零退出、`PARTIAL` 或 `FAIL` 即停止。

## Windows 本地核验

审核 ZIP 的 `candidate/` 是候选文件，`sources/` 是运行时依赖闭包，`evidence/` 有原始执行和测试日志。

```powershell
python scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE) { throw 'workstream guard failed' }
$wf = 'scripts.workflows.benchmarks.run_merc_design003_paired5seed'
conda run -n m3ed_mmgcn python -B -m $wf plan
if ($LASTEXITCODE) { throw 'plan failed' }
$cpuBatch = 'design003_pair_cpu_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
conda run -n m3ed_mmgcn python -B -m $wf smoke --batch-id $cpuBatch --epochs 2
if ($LASTEXITCODE) { throw 'CPU smoke failed' }
conda run -n m3ed_mmgcn python -B -m $wf collect --mode synthetic --batch-id $cpuBatch
if ($LASTEXITCODE) { throw 'CPU collect failed' }
$reviewZip = Join-Path $PWD 'tmp/design003_paired5seed_review/MERC_DESIGN_003_PAIRED_MULTISEED_CONFIRMATION_001_REVIEW.zip'
Get-Item -LiteralPath $reviewZip | Select-Object FullName,Length
Get-FileHash -LiteralPath $reviewZip -Algorithm SHA256
```

以下仅由用户在审核后手动执行。有无关 dirty 项，逐路径暂存。

```powershell
$files = @(
  'configs/multidag_cl/deep_integrated_003_multiseed/paired_v1.yaml'
  'scripts/runtime/multidag_cl_deep_integrated_003_multiseed/spec.py'
  'scripts/runtime/multidag_cl_deep_integrated_003_multiseed/model.py'
  'scripts/runtime/multidag_cl_deep_integrated_003_multiseed/runtime.py'
  'scripts/runtime/multidag_cl_deep_integrated_003_multiseed/history.py'
  'scripts/analysis/models/multidag_cl/deep_integrated_003_multiseed_analysis.py'
  'scripts/workflows/benchmarks/run_merc_design003_paired5seed.py'
  'tests/models/multidag_cl/deep_integrated_003_multiseed/test_confirmation.py'
  'docs/research/design003_paired5seed/IMPLEMENTATION_REPORT.md'
  'docs/research/design003_paired5seed/TEST_REPORT.md'
  'docs/research/design003_paired5seed/TASK_STATE.yaml'
  'docs/research/design003_paired5seed/RUNBOOK.md'
)
if (git diff --cached --name-only) { throw 'staging area already contains changes' }
git add -- $files
if ($LASTEXITCODE) { throw 'exact git add failed' }
if (Compare-Object ($files | Sort-Object) ((git diff --cached --name-only) | Sort-Object)) { throw 'staged files differ' }
git diff --cached --check
if ($LASTEXITCODE) { throw 'staged diff check failed' }
git --no-pager diff --cached --stat
```

审核 staged 内容后手动提交、记录完整 SHA，再手动执行 `git push origin HEAD:refs/heads/feat/multidag-cl-paper-reimplementation`。

## Ubuntu 同步

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
git status --short || exit 1
git fetch origin refs/heads/feat/multidag-cl-paper-reimplementation || exit 1
fetched=$(git rev-parse FETCH_HEAD) || exit 1
printf '%s\n' "$fetched"
git --no-pager log --oneline HEAD.."$fetched" || exit 1
git --no-pager diff --name-status HEAD.."$fetched" || exit 1
read -r -p 'GPT-reviewed full candidate HEAD: ' approved
test "$fetched" = "$approved" || exit 1
git merge --ff-only "$approved" || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
```

seed100 默认读取旧批次正式路径。Fusion 全链路包可由 Windows 传入，Ubuntu 先执行 `mkdir -p ~/research_lh/m3ed_mmgcn_clean/tmp/merc_history`。

```powershell
$remote = Read-Host 'Ubuntu SSH login or Host alias'
$fusion = Get-Item -LiteralPath 'D:\研究生资料\情感机器人\analyze\fuison-失败\CT_MultiDAG_Fusion全链路科研归档_20261123.tar.gz'
$expectedFusion = '0be8cc3329df005fadbbf2e4680d97195eafa44f47834cf1ff29a9f52978c1b1'
if ((Get-FileHash -LiteralPath $fusion.FullName -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedFusion) { throw 'Fusion archive SHA differs' }
scp $fusion.FullName "$($remote):research_lh/m3ed_mmgcn_clean/tmp/merc_history/fusion_20261123.tar.gz"
if ($LASTEXITCODE) { throw 'Fusion upload failed' }
```

## 用户授权后预检

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design003_paired5seed
projection=../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1
batch=design003_paired5seed_20261130_01
group=outputs/20261130/merc_deep_integrated_003_paired5seed
logs="$group/logs/launcher/$batch"
state="$group/manifests/batches/$batch"
mkdir -p "$logs" || exit 1
test -n "$approved" && test "$(git rev-parse HEAD)" = "$approved" || exit 1
test ! -e "$logs/preflight.log" && test ! -e "$state/state.json" || exit 1
python -B -m "$wf" preflight --approved-head "$approved" --projection-dir "$projection" 2>&1 | tee "$logs/preflight.log"
rcs=("${PIPESTATUS[@]}")
test "${rcs[0]}" -eq 0 && test "${rcs[1]}" -eq 0 || exit 1
sha256sum "$state/preflight.json" "$state/sampler_tapes.json" || exit 1
python -B -m "$wf" status || exit 1
```

查阅 `f0_disposition`。历史 Best 字节缺失但预测和 sampler 可复算时显示 `REFERENCE_ONLY`。冲突进入 `PARTIAL` 回审。V100 只执行合成型 FP32 预检，回执写入零 optimizer updates。保留失败现场和原日志。

## 用户批准回执后执行

重连可从同批次回执读取 HEAD，预检 SHA 仍须来自已审核记录。三种后台入口按状态选其一。

```bash
cd ~/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
wf=scripts.workflows.benchmarks.run_merc_design003_paired5seed
batch=design003_paired5seed_20261130_01
group=outputs/20261130/merc_deep_integrated_003_paired5seed
state="$group/manifests/batches/$batch"
logs="$group/logs/launcher/$batch"
head=$(python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["git_head"])' "$state/preflight.json") || exit 1
test "$(git rev-parse HEAD)" = "$head" || exit 1
read -r -p 'GPT-reviewed preflight SHA256: ' receipt
test "$(sha256sum "$state/preflight.json" | cut -d' ' -f1)" = "$receipt" || exit 1
common=(--approved-head "$head" --preflight-sha "$receipt")
python -B -m "$wf" status || exit 1
```

```bash
# 首次启动
test ! -e "$logs/train.log" || exit 1
nohup python -B -m "$wf" run "${common[@]}" >"$logs/train.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" >"$logs/train.pid"
ps -p "$pid" -o pid,args
```

```bash
# 恢复中断训练
nohup python -B -m "$wf" resume-training "${common[@]}" >>"$logs/resume-training.log" 2>&1 &
ps -p "$!" -o pid,args
```

```bash
# 全部臂完成后恢复分析
nohup python -B -m "$wf" resume-analysis "${common[@]}" >>"$logs/resume-analysis.log" 2>&1 &
ps -p "$!" -o pid,args
```

```bash
python -B -m "$wf" status
tail -n 40 "$logs/train.log"
python -B -m "$wf" collect || exit 1
archive="$group/analysis/batches/$batch.tar.gz"
python -B -m "$wf" verify "$archive" || exit 1
sha256sum "$archive" || exit 1
```

Windows 下载并校验归档。`--redraw-dir` 读取包内表格重绘。

```powershell
$remote = Read-Host 'Ubuntu SSH login or Host alias'
$expectedSha = Read-Host 'Verified Ubuntu archive SHA256'
$name = 'design003_paired5seed_20261130_01.tar.gz'
$out = Join-Path $PWD 'tmp/design003_paired5seed_return'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$archive = Join-Path $out $name
if (Test-Path -LiteralPath $archive) { throw 'local archive already exists' }
scp "$($remote):research_lh/m3ed_mmgcn_clean/outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/$name" $archive
if ($LASTEXITCODE) { throw 'SCP failed' }
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedSha) { throw 'download SHA differs' }
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_design003_paired5seed verify $archive --redraw-dir "$out/redraw"
if ($LASTEXITCODE) { throw 'archive verification failed' }
```
