# V2-R03 操作手册

以下命令均从 MULTIDAG 仓库根目录执行。当前交付阶段仅批准本地合成计算、静态核验和交接。真实 Ubuntu 预检与正式 Train/Dev 需要各自批准。检查工作区的真实 HEAD、origin、状态和空暂存区，再按白名单逐路径人工同步。快照仅用于本地复核。

## 本地 CPU 合成

```powershell
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
$entry = 'scripts.workflows.benchmarks.run_merc_v2_r03'
python -B -m $entry --help
python -B -m $entry plan
python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/v2_r03
python -B -m $entry smoke --experiment-date 20261210 --batch-id example_r03 --epochs 2 --stop-after 1
python -B -m $entry resume-training --synthetic --experiment-date 20261210 --batch-id example_r03
python -B -m $entry status --synthetic --experiment-date 20261210 --batch-id example_r03
python -B -m $entry collect --synthetic --experiment-date 20261210 --batch-id example_r03
python -B -m $entry verify tmp/r2_implementation_003/runs/20261210/merc_v2_r03_synthetic/analysis/batches/example_r03.tar.gz
```

合成 OFF 使用仓库内候选 YAML 副本，把 `enabled: true` 改为 `enabled: false`，并通过 `--config` 传入。恢复时给相同 `--config`、日期和 ID。

## 获批后执行原 A 协议预检

在已授权 Ubuntu 工作区执行 `git rev-parse HEAD` 和 MULTIDAG guard。同步由用户手工完成，以下命令使用实际获批的完整 SHA、新批次日期和 ID。同一批全程使用相同资产路径。`history-check`、真实预检和正式运行可按需覆盖 `--original-archive`、`--paired-archive` 和 `--projection-dir`。默认是原 V1 A 协议 archive 位置和原相对 Train/Dev-only 投影。

```bash
conda activate m3ed_mmgcn
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B scripts/dev/check_workstream.py multidag
git --no-pager rev-parse HEAD
entry=(python -B -m scripts.workflows.benchmarks.run_merc_v2_r03)
batch=(--experiment-date "$DATE" --batch-id "$ID" --approved-head "$APPROVED_HEAD")

"${entry[@]}" history-check
"${entry[@]}" real-structure-preflight "${batch[@]}" --approve-real-preflight
"${entry[@]}" gpu-preflight "${batch[@]}" --approve-real-preflight --structure-sha "$STRUCTURE_SHA"
"${entry[@]}" status --experiment-date "$DATE" --batch-id "$ID"
```

读取 `structure_sha256`，由审批方确认后用于 `STRUCTURE_SHA`。两份预检输出位于 `outputs/$DATE/merc_v2_r03/manifests/batches/$ID/`。成功回传 `state.json`、`structure.json`、`preflight.json` 及文件 SHA。保持原 V100 环境的 Python 3.9.25、Torch 2.6.0+cu118、24 Torch 线程及历史数值设置。历史缺档退出 3，身份错误按具体门禁退出。保持失败证据。若中断前回执尚未发布，`structure_passed` 阶段可重试 GPU。静态失败使用新批次记录，保持原 ID 及失败证据。

## 获得单独正式批准后

`PREFLIGHT_SHA` 取已审批 GPU 回执的实际 SHA。正常路径只启动一次 `run`。每次运行使用本批 ID，状态查看命令与预检相同。检查命令返回码和日志后再执行下一步。

```bash
"${entry[@]}" run "${batch[@]}" --preflight-sha "$PREFLIGHT_SHA" --formal-train-dev
```

若训练中断且 `result.json` 尚未提交，用 `resume-training` 恢复最近完整 epoch。若结果已提交而分析未完成，用 `resume-analysis` 重做分析。以下两条按状态择一执行。

```bash
"${entry[@]}" resume-training "${batch[@]}" --preflight-sha "$PREFLIGHT_SHA" --formal-train-dev
"${entry[@]}" resume-analysis "${batch[@]}" --preflight-sha "$PREFLIGHT_SHA"
"${entry[@]}" collect "${batch[@]}"
"${entry[@]}" verify "outputs/$DATE/merc_v2_r03/analysis/batches/$ID.tar.gz"
```

权重留在 `runs/v2_r03_s100_$ID/`。成功回传分析 tar.gz、验证回执和 SHA256，两份预检及本批日志。分析包含主 FULL、同权重去同人参照、类别对、对话配对 Bootstrap、前驱误差和完整训练轨迹。正式受保护资产只通过授权服务器与已批准的回传渠道操作。
