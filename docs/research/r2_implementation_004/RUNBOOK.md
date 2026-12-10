# V2-R04 操作手册

2026-12-10 · MULTIDAG · Protocol A · Test HOLD

## Windows 合成资格和训练恢复

以下命令从仓库根运行。`r04_doc_on`、`r04_doc_off` 和 `r04_doc_resume` 是新增批次 ID，第二次运行时另选批次 ID。未提交源码可运行合成流程。执行和恢复之间需保持代码、配置和 HEAD 一致。

```powershell
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 plan
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 history-check
New-Item -ItemType Directory -Force -Path tmp/r2_implementation_004 | Out-Null
$r04On = 'configs/multidag_cl/v2_r04/seed100.yaml'
$r04Off = 'tmp/r2_implementation_004/replay_off.yaml'
if (Test-Path -LiteralPath $r04Off) { throw "An OFF recipe already exists at $r04Off" }
[IO.File]::WriteAllText((Join-Path (Get-Location) $r04Off), ((Get-Content -Raw -LiteralPath $r04On).Replace('enabled: true','enabled: false')), [Text.UTF8Encoding]::new($false))
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 smoke --experiment-date 20261210 --batch-id r04_doc_on --epochs 3
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 smoke --config $r04Off --experiment-date 20261210 --batch-id r04_doc_off --epochs 3
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 smoke --experiment-date 20261210 --batch-id r04_doc_resume --epochs 3 --stop-after 1
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 status --synthetic --experiment-date 20261210 --batch-id r04_doc_resume
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 resume-training --synthetic --experiment-date 20261210 --batch-id r04_doc_resume
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 collect --synthetic --experiment-date 20261210 --batch-id r04_doc_resume
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 verify tmp/r2_implementation_004/runs/20261210/merc_v2_r04_synthetic/analysis/batches/r04_doc_resume.tar.gz
python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/v2_r04
```

若训练已生成 `result.json`、批次处于 `training` 或 `analysis`，且归档发布中断，用同一批次执行以下命令。专项测试通过模拟发布中断复现此入口。

```powershell
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 resume-analysis --synthetic --experiment-date 20261210 --batch-id r04_doc_resume
```

## Ubuntu 预检命令，待独立批准

以下步骤面向用户审核并同步本次 Git 白名单之后的正式工作区。`R04_BASE` 是批准的实施基点。预检入口要求完整候选源码已包含于当前审核通过的 HEAD，且导入闭包与该 HEAD 字节一致。使用当前提交 SHA 绑定预检与后续运行。

```bash
set -euo pipefail
cd /home/zhiyuan/research_lh/m3ed_mmgcn_clean
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
R04_BASE=be6faf129bc22ec47ee106fca0d71f4be5091acd
R04_HEAD=$(git rev-parse --verify HEAD)
git merge-base --is-ancestor "$R04_BASE" "$R04_HEAD"
test "$R04_HEAD" != "$R04_BASE"
R04_DATE=20261210
R04_BATCH=r2_v2_r04_seed100_01
R04_ROOT="outputs/$R04_DATE/merc_v2_r04"
R04_MANIFEST="$R04_ROOT/manifests/batches/$R04_BATCH"
R04_ORIG=outputs/20261130/merc_deep_integrated_003/analysis/batches/design003_seed100_20261130_01.tar.gz
R04_PAIRED=outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/design003_paired5seed_20261130_01.tar.gz
R04_PROJECTION=../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1
printf '%s  %s\n' 7b14f99c2df24d01af93904734c886ad48ede48c7d207149e9c0ff4245791a76 "$R04_ORIG" \
  e59344e5e30c88113a078e7c947a4d49d6137a97b20e867948dcb8d1a0938931 "$R04_PAIRED" | sha256sum -c -
R04_HIST=(--original-archive "$R04_ORIG" --paired-archive "$R04_PAIRED" --projection-dir "$R04_PROJECTION")
R04_JOB=(--approved-head "$R04_HEAD" --experiment-date "$R04_DATE" --batch-id "$R04_BATCH")
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 history-check "${R04_HIST[@]}"
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 real-structure-preflight "${R04_JOB[@]}" "${R04_HIST[@]}" --approve-real-preflight
R04_STRUCTURE_SHA=$(sha256sum "$R04_MANIFEST/structure.json" | cut -d ' ' -f 1)
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 gpu-preflight "${R04_JOB[@]}" "${R04_HIST[@]}" --approve-real-preflight --structure-sha "$R04_STRUCTURE_SHA"
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 status --experiment-date "$R04_DATE" --batch-id "$R04_BATCH"
```

`real-structure-preflight` 按原 validator 校验 100/4830、20/980、210 批采样带、标签/顺序和投影三文件 SHA。特征 PKL 只流式计算哈希。`gpu-preflight` 重新核对结构回执字节、V100 环境、原共同及独立 P/J 初始化、首更新 RNG 的合成复现、CUDA 梯度与在线合同、最大 Train 对话 B16 压力、显存和磁盘。目录保留 `structure.json`、`preflight.json`、`state.json`。结构/GPU 回执的五项 Test 计数、真实推理和优化器更新均须为零。

## 正式执行命令，仅在独立批准后使用

沿用上节的同一 shell 变量和已审核回执。初次调用 `run`。训练中断时调用 `resume-training`，分析中断时调用 `resume-analysis`。`collect` 需要状态 `complete`。

```bash
R04_PREFLIGHT_SHA=$(sha256sum "$R04_MANIFEST/preflight.json" | cut -d ' ' -f 1)
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 run "${R04_JOB[@]}" "${R04_HIST[@]}" --preflight-sha "$R04_PREFLIGHT_SHA" --formal-train-dev
```

```bash
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 resume-training "${R04_JOB[@]}" "${R04_HIST[@]}" --preflight-sha "$R04_PREFLIGHT_SHA" --formal-train-dev
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 resume-analysis "${R04_JOB[@]}" "${R04_HIST[@]}" --preflight-sha "$R04_PREFLIGHT_SHA"
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 collect "${R04_JOB[@]}"
python -B -m scripts.workflows.benchmarks.run_merc_v2_r04 verify "$R04_ROOT/analysis/batches/$R04_BATCH.tar.gz"
```
