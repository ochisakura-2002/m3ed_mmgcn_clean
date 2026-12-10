# V2-R03-BCE 远端预检与正式执行

当前交接授权覆盖本地合成检查。下面的 Ubuntu 步骤分别等待同步、真实预检和正式 Train/Dev 的批准。保持同一日期、批次 ID、完整 HEAD 与资产路径贯穿所有阶段。

## 1. 工作区与同步

本地从仓库根目录运行 `python -B scripts/dev/check_workstream.py multidag`、`git status --short` 和 `git diff --cached --name-status`。检查 HEAD 为原基点 `97b438f270d7ef6e7a4274398f3929f7cec0b80d`。仅在人工审核时按 `GIT_WHITELIST.txt` 精确暂存本任务文件。PowerShell 可用 `$files = Get-Content docs/research/r2_attribution_003/GIT_WHITELIST.txt` 与 `git add -- $files`。审核暂存文件名和 `git diff --cached --check`，由用户手动提交和推送到 `feat/multidag-cl-paper-reimplementation`。归档 ZIP、证据及现有未提交内容留在本地。

Ubuntu 使用原 MULTIDAG 工作区与 Conda 环境。授权后执行 `git fetch origin refs/heads/feat/multidag-cl-paper-reimplementation`，核验从基点到实际批准 SHA 的文件变化，检查远端工作区状态，再 `git merge --ff-only "$APPROVED_HEAD"`。每步失败即停，记录终端回执。正式入口校验完整 Git HEAD、MULTIDAG guard 和 tracked 源码闭包。原历史归档保持其原始身份，BCE 使用本轮新的已批准 SHA。

## 2. 获批后执行真实预检

在现有 Ubuntu 仓库根目录激活 `m3ed_mmgcn`。使用历史 V100 环境，单卡、Python 3.9.25、Torch 2.6.0+cu118、24 Torch 线程和原数值环境。设置以下变量，`DATE` 使用实际实验日期，`ID` 使用单一批准的 BCE 批次 ID，`R03_ARCHIVE` 指向批准的原始 R03 分析 tar.gz，`APPROVED_HEAD` 为 BCE 提交的实际 40 位 SHA。

```bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B scripts/dev/check_workstream.py multidag
git --no-pager rev-parse HEAD
printf '%s  %s\n' 534e81ec226250a82267ae0187a36a70583aa6cad5c3e215e27502c627663112 "$R03_ARCHIVE" | sha256sum --check -
entry=(python -B -m scripts.workflows.benchmarks.run_merc_v2_r03_bce)
batch=(--experiment-date "$DATE" --batch-id "$ID" --approved-head "$APPROVED_HEAD")
assets=(--r03-archive "$R03_ARCHIVE")
manifest="outputs/$DATE/merc_v2_r03_bce/manifests/batches/$ID"
logdir="outputs/$DATE/merc_v2_r03_bce/logs/launcher/$ID"
```

默认 V1 原始、paired5seed 归档与 Train/Dev-only 投影使用原 R03 的仓库相对路径。若已批准资产存放在别处，向 `assets` 增加 `--original-archive`、`--paired-archive`、`--projection-dir` 对应路径，保持文件字节一致。依次执行并检查每条命令的退出码。

```bash
mkdir -p "$logdir"
"${entry[@]}" history-check "${assets[@]}"
(set -o noclobber; "${entry[@]}" real-structure-preflight "${batch[@]}" "${assets[@]}" --approve-real-preflight > "$logdir/structure.log" 2>&1)
sha256sum "$manifest/structure.json"
cat "$logdir/structure.log"
```

结构预检对冻结人口、两份 V1 历史、R03 正式归档及其原预检回执作离线认证，复核 R03/V1 的 Best/E30、初始化、采样及历史 RNG。Train/Dev 特征文件仅流式哈希。30 轮的逐批分母、支持和 Dialog ID 需要与 210 条历史记录匹配，总主曝光 144,900、历史支持 138,900。以实际文件 SHA 登记 `STRUCTURE_SHA`，批准后执行以下命令。

```bash
(set -o noclobber; "${entry[@]}" gpu-preflight "${batch[@]}" "${assets[@]}" --approve-real-preflight --structure-sha "$STRUCTURE_SHA" > "$logdir/gpu-preflight.log" 2>&1)
cat "$logdir/gpu-preflight.log"
sha256sum "$manifest/structure.json" "$manifest/preflight.json"
"${entry[@]}" status --experiment-date "$DATE" --batch-id "$ID"
```

GPU 预检逐位核对原初始化和首更新 RNG。用合成 CUDA 张量验证 FP64 参考、梯度、V1 FULL / Dropout、Dense/Scan/Step，以及按原最大训练长度进行的前后向和显存测量。预检的真实推理与优化更新均为零，Test 五项为零。仅当状态为 `preflight_passed` 且两个回执、配置和批准 HEAD 都匹配时进入正式批准。缺档、身份差异、资源不足、CUDA 失败或 PARTIAL 先保存日志和状态并回审。静态预检登记后失败时保留该批次。GPU 回执发布前的中断可由批准方确认后在原 `structure_passed` 批次重试，重试日志使用新文件名。

## 3. 获单独正式授权后执行一次

把批准的 GPU 回执文件 SHA 写入 `PREFLIGHT_SHA`。先检查同一批次的 `state.json`、进程命令行和 GPU 占用，状态应为 `preflight_passed`。正式运行及恢复需要相同的源码、配置、资产和回执。

```bash
nohup "${entry[@]}" run "${batch[@]}" "${assets[@]}" --preflight-sha "$PREFLIGHT_SHA" --formal-train-dev > "$logdir/run.log" 2>&1 &
printf '%s\n' "$!" > "$logdir/run.pid"
"${entry[@]}" status --experiment-date "$DATE" --batch-id "$ID"
tail -n 60 "$logdir/run.log"
```

只在原进程已退出后选择对应的恢复入口。状态为 `training` 且 `result.json` 尚未提交时，从最近完整 epoch 恢复。结果已经提交且状态为 `training` 或 `analysis` 时恢复分析。INVALID 保留证据并回审。

```bash
"${entry[@]}" resume-training "${batch[@]}" "${assets[@]}" --preflight-sha "$PREFLIGHT_SHA" --formal-train-dev
"${entry[@]}" resume-analysis "${batch[@]}" "${assets[@]}" --preflight-sha "$PREFLIGHT_SHA"
```

以上两条按状态择一。完成后收集并核验归档。

```bash
archive="outputs/$DATE/merc_v2_r03_bce/analysis/batches/$ID.tar.gz"
"${entry[@]}" collect "${batch[@]}"
"${entry[@]}" verify "$archive"
sha256sum "$archive" "$manifest/structure.json" "$manifest/preflight.json" "$manifest/state.json"
```

正式交付以状态 `complete`、归档回读 `PASS`、210 次更新、原人口、Best/E30 和可重绘表图为准。用已批准的传输渠道回传轻量分析包、三个回执、终端日志和 SHA256。例如在接收端用 `scp "$REMOTE:$REMOTE_REPO/$archive" .`，其中 `REMOTE`、`REMOTE_REPO` 为获批连接与远端仓库位置。权重在 `runs/v2_r03_bce_s100_$ID/checkpoints/` 留存。

可选 V1 参照诊断另行申请。在原认证运行目录核验 V1 Best checkpoint 与两份历史归档的最佳权重 SHA，再按原 Protocol A 工厂加载同一权重和 Dev-only 投影。先让原 FULL 回放匹配已认证 980 条身份、预测和数值容差，使用 R03 的 `representations` 和 `deterministic_classifier` 求 `R_c + R_o` 的 FP32 参照输出。单独封存逐话语、checkpoint/投影 SHA、容差、原 FULL 对照和 Test HOLD 回执。当前远端权重及推理入口尚待核验，BCE 批次独立完成。
