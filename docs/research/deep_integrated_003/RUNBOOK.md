# DESIGN_003 执行手册

当前阶段允许 Windows 本地合成验收与历史只读认证。Ubuntu 命令为后续获批操作。使用现有 `m3ed_mmgcn` 环境。

## Windows 本地检查

```powershell
python scripts/dev/check_workstream.py multidag
conda activate m3ed_mmgcn
$wf = 'scripts.workflows.benchmarks.run_merc_deep_integrated_003'
python -B -m $wf --help
python -B -m $wf plan
python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/deep_integrated_003
python -B -m $wf history --e1-archive "$e1Archive" --d-stage-b-archive "$dStageBArchive"
python -B -m $wf smoke --experiment-date 20261130 --batch-id design003_review_local_01 --epochs 2
python -B -m $wf status --mode synthetic --experiment-date 20261130 --batch-id design003_review_local_01
python -B -m $wf collect --mode synthetic --experiment-date 20261130 --batch-id design003_review_local_01
```

`$e1Archive` 与 `$dStageBArchive` 为用户现有两个只读归档的本地路径。合成批次 ID 每次手动指定，重复 ID 被拒绝。合成归档位于 `tmp/deep_integrated_003/<日期>/merc_deep_integrated_003_synthetic/analysis/batches/<batch_id>.tar.gz`。用 `--stop-after 1` 在 E01 提交后实测中断，用相同批次的 `resume-training --mode synthetic` 恢复。分析故障走 `resume-analysis --mode synthetic`，每次传原日期与 ID。

## 审核后由用户在 Windows 同步

审核 ZIP 内的 `CANDIDATE_FILES_SHA256.txt` 和实际 diff 对应 `REQUIRED_MODIFIED_FILES.txt`。检查 guard、完整 HEAD 与暂存范围。审核通过后由用户逐路径操作。

```powershell
python scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE -ne 0) { throw 'Workstream guard failed' }
git --no-pager diff --cached --quiet
if ($LASTEXITCODE -ne 0) { throw 'Index must be empty before staging' }
$candidate = @(Get-Content 'docs/research/deep_integrated_003/REQUIRED_MODIFIED_FILES.txt' |
    Where-Object { $_.Trim() })
git add -- $candidate
if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
$staged = @(git --no-pager diff --cached --name-only)
if (Compare-Object ($candidate | Sort-Object) ($staged | Sort-Object)) { throw 'Unexpected staged paths' }
git --no-pager diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Staged diff check failed' }
git --no-pager diff --cached --stat
git commit -m 'Implement DESIGN_003 CT-MultiDAG candidate batch'
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git rev-parse HEAD
git push origin HEAD:refs/heads/feat/multidag-cl-paper-reimplementation
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
```

记录提交的完整 SHA 交给下一阶段审核。

## Ubuntu 用户批准后执行预检

```bash
cd /home/zhiyuan/research_lh/m3ed_mmgcn_clean || exit 1
conda activate m3ed_mmgcn || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
git --no-pager status --short
git --no-pager diff --cached --quiet || exit 1
read -r -p 'Approved full commit SHA: ' approved
[[ "$approved" =~ ^[0-9a-f]{40}$ ]] || exit 1
git fetch origin refs/heads/feat/multidag-cl-paper-reimplementation || exit 1
test "$(git rev-parse FETCH_HEAD)" = "$approved" || exit 1
git --no-pager log --oneline HEAD.."$approved" || exit 1
git --no-pager diff --stat HEAD.."$approved" || exit 1
# 审核上述内容后单独执行下一行
git merge --ff-only "$approved" || exit 1
test "$(git rev-parse HEAD)" = "$approved" || exit 1
python -B scripts/dev/check_workstream.py multidag || exit 1
```

使用已批准的 GPU 选择、CuBLAS、OMP/MKL 和原 D/PIL 环境值。预检校验真实数据、F0/D0、历史 CPU 初始化、设备源身份和新臂资源。用户可将 E1 归档放在合法本地资产目录后传给 `--e1-archive`。可选路径缺失只保留 B0 摘要。

```bash
wf=scripts.workflows.benchmarks.run_merc_deep_integrated_003
projection=/home/zhiyuan/research_lh/data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1
read -r -p 'Experiment date YYYYMMDD: ' day
read -r -p 'Approved batch ID: ' batch
read -r -p 'E1 archive path: ' e1
test -f "$e1" || exit 1
group="outputs/$day/merc_deep_integrated_003"
logs="$group/logs/launcher/$batch"
mkdir -p "$logs" || exit 1
python -B -m "$wf" preflight --experiment-date "$day" --batch-id "$batch" \
  --approved-head "$approved" --projection-dir "$projection" --e1-archive "$e1" \
  2>&1 | tee "$logs/preflight.log"
rcs=("${PIPESTATUS[@]}")
test "${rcs[0]}" -eq 0 && test "${rcs[1]}" -eq 0 || exit 1
state="$group/manifests/batches/$batch"
sha256sum "$state/preflight.json" "$state/sampler_tape.json" || exit 1
python -B -m "$wf" status --mode formal --experiment-date "$day" --batch-id "$batch" || exit 1
```

保留原 `day`、`batch`、完整 HEAD、E1 路径、投影、preflight SHA 和日志目录供重连。PASS 回执包含 0 updates 和四臂资源结果。PARTIAL 保留 P-Original 错误，四臂入口继续禁止。W/N0/P-Track 保持 30×7×3=630 updates 的单独候选方案待 GPT 和用户回审。共享故障按回执的原始错误处理。

## 正式训练、状态与恢复

在用户明确批准训练后按原批次读取已审核的 PASS 回执 SHA。重复启动会被批次状态、运行目录或进程锁拒绝。保证日志路径存在并确认进程及批次身份后再进行恢复。

```bash
read -r -p 'Approved preflight SHA256: ' receipt
test "$(sha256sum "$state/preflight.json" | cut -d' ' -f1)" = "$receipt" || exit 1
common=(--experiment-date "$day" --batch-id "$batch" --approved-head "$approved"
        --projection-dir "$projection" --e1-archive "$e1" --preflight-sha "$receipt")
nohup python -B -m "$wf" run "${common[@]}" >"$logs/train.log" 2>&1 &
pid=$!
echo "$pid" >"$logs/train.pid"
ps -p "$pid" -o pid,args
python -B -m "$wf" status --mode formal --experiment-date "$day" --batch-id "$batch"
```

训练中断时按同一 `common` 参数执行 `resume-training`。四臂均 COMPLETE 而归档未就绪时改用 `resume-analysis`。

```bash
python -B -m "$wf" resume-training --mode formal "${common[@]}"
python -B -m "$wf" resume-analysis --mode formal "${common[@]}"
```

按当前阶段二选一。恢复从最近事务化 epoch 继续，保留 Best 和已完成臂。分析恢复检查归档和 checkpoint 身份。

## 回传和重绘

```bash
python -B -m "$wf" collect --mode formal --experiment-date "$day" --batch-id "$batch" || exit 1
archive="$group/analysis/batches/$batch.tar.gz"
python -B -m "$wf" verify "$archive" || exit 1
sha256sum "$archive" || exit 1
```

在本地用 `scp` 拉取上一步的同一归档并比对 SHA256。`zhiyuan@<服务器>` 由用户替换为已有 SSH 主机。

```powershell
scp "zhiyuan@<服务器>:/home/zhiyuan/research_lh/m3ed_mmgcn_clean/outputs/<日期>/merc_deep_integrated_003/analysis/batches/<batch_id>.tar.gz" .
Get-FileHash "<batch_id>.tar.gz" -Algorithm SHA256
python -B -m $wf verify "<batch_id>.tar.gz"
```

重绘时把已验证归档解压至独立目录，再执行 `python -B -m $wf replot "<独立解压目录>"`。
