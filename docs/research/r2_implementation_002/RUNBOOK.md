# V2-R02-CS 运行手册

在 MULTIDAG 仓库根执行。配置为 `configs/multidag_cl/v2_r02_cs/seed100.yaml`。Windows 已验证 CPU 合成。以下 Ubuntu 命令为用户同步后执行的独立预检与获批后执行的正式命令。

## Windows 合成复核

```powershell
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs --help
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs plan
python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/v2_r02_cs
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs smoke --experiment-date 20261209 --batch-id example_continuous --epochs 2
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs smoke --experiment-date 20261209 --batch-id example_resume --epochs 2 --stop-after 1
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs resume-training --synthetic --experiment-date 20261209 --batch-id example_resume
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs collect --synthetic --experiment-date 20261209 --batch-id example_resume
python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs verify tmp/r2_implementation_002/runs/20261209/merc_v2_r02_cs_synthetic/analysis/batches/example_resume.tar.gz
```

合成结果默认落在 `tmp/r2_implementation_002/runs/`。同一批 ID 只用于同次执行生命周期。YAML `enabled: false` 可用仓库内独立配置副本通过 `--config` 做 OFF 合成控制。

## Ubuntu 历史认证、Train 静态与 GPU 合成预检

按文件白名单人工同步，核对批准 SHA 后使用对应 checkout。以下命令可保存为独立脚本按步骤执行。将 `APPROVED_HEAD`、`DATE`、`ID` 设为实际值，确认每个门禁通过再运行下一步。按历史环境使用单张 V100、Conda `m3ed_mmgcn`、Python 3.9.25、Torch 2.6.0+cu118、24 Torch 线程。原有效设备设置为 `CUDA_VISIBLE_DEVICES=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，原 MKL/OMP/OpenBLAS 线程环境变量和 `LD_PRELOAD` 未设置。已有设备占用或环境不匹配时保留门禁失败现场。

```bash
conda activate m3ed_mmgcn
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B scripts/dev/check_workstream.py multidag
git --no-pager rev-parse HEAD

# 设定此次批准的完整 Git SHA、YYYYMMDD 及未使用批次 ID
APPROVED_HEAD='<approved full SHA>'
DATE='<YYYYMMDD>'
ID='<new batch ID>'
entry=(python -B -m scripts.workflows.benchmarks.run_merc_v2_r02_cs)
batch=(--experiment-date "$DATE" --batch-id "$ID" --approved-head "$APPROVED_HEAD")

"${entry[@]}" history-check
"${entry[@]}" pairing-preflight "${batch[@]}"
"${entry[@]}" gpu-preflight "${batch[@]}"
"${entry[@]}" status --experiment-date "$DATE" --batch-id "$ID"
```

`history-check` 复用历史原始及配对归档的认证器。默认查找 `outputs/20261130/merc_deep_integrated_003/analysis/batches/design003_seed100_20261130_01.tar.gz` 和 `outputs/20261130/merc_deep_integrated_003_paired5seed/analysis/batches/design003_paired5seed_20261130_01.tar.gz`。实际位置不同，用 `--original-archive`、`--paired-archive` 指定，同一批的历史认证、GPU 预检及训练/分析命令使用相同位置。

`pairing-preflight` 默认投影 `../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1`，旧采样证据来自 `outputs/20261209/merc_v2_r01_r/analysis/batches/r2_v2_r01_r_seed100_01.tar.gz`。用 `--projection-dir`、`--r01-archive` 覆盖实际位置，同一批的相关命令复用这些参数。静态预检回执含全期、每类、各 Session 覆盖率和 `pairing_sha256`。退出 8 或 `pairing_below_target` 即停止。退出 3 查授权资产，保留失败批次；补齐后使用新 ID 重新执行静态预检。身份/数值失败保留回执，交回审议。

`gpu-preflight` 要求同批真实静态覆盖已通过。它对比 V1 历史采样内容和初始化，使用合成特征做预激活、Dense/Scan/Step 和 V100 资源检查。GPU 资源表含相同 16 对话输入下 ON/OFF 合成前向与反向中位数、峰值 allocated bytes 和差值。GPU 预检不进行优化更新或模型真实推理。成功后读取 `preflight.json` 和实际 `preflight_sha256`。同 HEAD 和资产下 `gpu_preflight_failed` 可在核对故障后重试同批；源码发生变更时按新身份重新预检。

## 独立正式审批之后

```bash
# 仅在取得本轮正式训练批准后设为同一批 GPU 预检的实际 SHA256
PREFLIGHT_SHA='<sha256 from approved preflight>'

"${entry[@]}" run "${batch[@]}" --preflight-sha "$PREFLIGHT_SHA" --formal-train-dev
"${entry[@]}" status --experiment-date "$DATE" --batch-id "$ID"
```

如进程在训练中断且该 run 的 `result.json` 尚未提交，恢复最近完整 epoch：

```bash
"${entry[@]}" resume-training "${batch[@]}" --preflight-sha "$PREFLIGHT_SHA" --formal-train-dev
```

若 `result.json` 已提交且分析失败，按同批恢复分析。完成后收集并独立验证归档：

```bash
"${entry[@]}" resume-analysis "${batch[@]}" --preflight-sha "$PREFLIGHT_SHA"
"${entry[@]}" collect "${batch[@]}"
"${entry[@]}" verify "outputs/$DATE/merc_v2_r02_cs/analysis/batches/$ID.tar.gz"
```

在 `outputs/$DATE/merc_v2_r02_cs/` 下，`manifests/batches/$ID/` 保留 `state.json`、`pairing_coverage.json` 和 `preflight.json`，`runs/v2_r02_cs_s100_$ID/` 保存 checkpoint 与 `result.json`，`analysis/batches/$ID/` 和同名 `.tar.gz` 保存表、图、配对摘要、锁定源与运行身份、独立检查的归档。`complete` 以归档回读和哈希一致为准。失败时先查 `state.json` 的 `phase`、`failure` 和进程状态。并发复用同批 ID 会被互斥或状态检查拒绝。

回传 `analysis/batches/$ID.tar.gz`、GPU 和配对覆盖汇总回执及其 SHA256。真实逐话语曝光、权重和特征保留在授权远端位置。归档的自然 logits 支持离线分类间隔及排序分析；覆盖与主分类裁决使用各自的身份和分母。 [同步文件清单](REQUIRED_MODIFIED_FILES.md)
