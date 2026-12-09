# V2-R01-R 操作交接

当前只允许本地合成路径。Ubuntu 入口供用户同步后、独立真实预检获批时使用。正式训练需再审批。

## Windows 本地复核

从 MULTIDAG 仓库根运行，选择未使用的批次编号。省略 `--synthetic-root` 时工件写入 `tmp/r2_implementation_001_runs` 下的标准层级。

```powershell
conda run -n m3ed_mmgcn python -B scripts/dev/check_workstream.py multidag
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r --help
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r plan
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r history-check
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r smoke --experiment-date YYYYMMDD --batch-id NEW_ID --epochs 2
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r verify ARCHIVE_PATH
```

本地路径使用确定性的 `SyntheticDialogues`。smoke 轮数由 CLI 单独指定，锁定配置为 30×7。合成归档 E30 表示 smoke 末轮，标记 synthetic。`history-check` 退出 3 表示归档缺失，4 表示身份冲突，7 表示不支持的历史 schema，5 表示执行错误。 [覆盖表](EXECUTION_PATH_COVERAGE.md)

## 独立 Ubuntu 预检（待批准）

用户按 [文件白名单](REQUIRED_MODIFIED_FILES.md) 确认后同步，核对实际 HEAD 和工作区 guard。使用项目原 Conda 与单张 V100 环境。`--original-archive` 与 `--paired-archive` 可指向真实归档，默认路径对应两个已登记批次。`--projection-dir` 指向认证 Train/Dev-only 投影。文件缺失不替换其他 run。预检为零优化步，读取真实投影以认证身份和采样带，数值与设备计时使用合成输入。

```bash
python -B scripts/dev/check_workstream.py multidag
python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r history-check
python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r preflight \
  --experiment-date YYYYMMDD --batch-id BATCH_ID --approved-head APPROVED_FULL_SHA
```

成功回执登记 `preflight.json`、`sampler_tape.json` 和 `state.json`。核对两历史归档、980 条配对、源码 SHA、设备环境、实际采样和初始化 SHA。Step P95 比值超目标则单列回审。后续调用传入原回执实际 `preflight_sha256`。

## 正式 Train/Dev（另批授权）

正式训练获批后在同环境、同日期和同批次复用已通过预检的 HEAD 与回执 SHA。预检若传入非默认路径，后续命令复用这些路径。

```bash
python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r run \
  --experiment-date YYYYMMDD --batch-id BATCH_ID --approved-head APPROVED_FULL_SHA \
  --preflight-sha PREFLIGHT_SHA256 --formal-train-dev
python -B -m scripts.workflows.benchmarks.run_merc_v2_r01_r status \
  --experiment-date YYYYMMDD --batch-id BATCH_ID
```

批次锁避免重复执行。`last_model.pt` 是最近完整 epoch 的提交点，保存 Best、optimizer、成功步序号和 RNG。中断后同批用 `resume-training`，和 `run` 参数相同。已有已提交 `result.json` 时用 `resume-analysis`，省略 `--formal-train-dev`。`collect` 以相同身份参数复核已发布包，`verify ARCHIVE_PATH` 可独立检查归档。

新路径位于 `outputs/<日期>/merc_v2_r01_r/` 的 `runs`、`manifests/batches`、`analysis/batches`。回传轻量归档、回执和 SHA，原始特征及权重留在原位置。验收包含 210 成功更新、归档可独立验证、Plot-Ready 表和 Test HOLD 五项零计数。资源与分类各记一条结果。
