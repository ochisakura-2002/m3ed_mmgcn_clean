# V2-R05 运行手册

工作流入口为 `python -B -m scripts.workflows.benchmarks.run_merc_v2_r05`。本次交付停在本地合成资格与远端准备。正式操作仅在 GPT 和用户分别批准对应阶段后执行。

## 本地合成

从本仓库根目录运行，批次 ID 用于隔离产物。建立一个只改 `enabled: false` 的临时 YAML 即可测试同入口的 V1 OFF 路径。

```powershell
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r05 plan
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r05 history-check
conda run -n m3ed_mmgcn python -B -m scripts.workflows.benchmarks.run_merc_v2_r05 synthetic-check --experiment-date 20261211 --batch-id r05_synth_01 --epochs 2
conda run -n m3ed_mmgcn python -B -m pytest -p no:cacheprovider -q tests/models/experimental/v2_r05/test_r05.py
conda run -n m3ed_mmgcn python -B -m scripts.runtime.multidag_cl_v2_r05.resources --length 64
```

`synthetic-check` 支持 `--stop-after 1`，原批次用 `resume-training` 加 `--synthetic` 接续。结果已经提交而导出中断时，同批次用 `resume-analysis --synthetic`，随后用 `status --synthetic`、`collect --synthetic` 与 `verify <archive>`。合成默认根为 `tmp/r2_implementation_005/runs`，也可用 `--synthetic-root`。

## 人工同步与远端预检

只按 `GIT_WHITELIST.txt` 人工审查、提交和同步。工作区内其他已有文件保持原状态。正式源码闭包需来自批准的完整提交，依赖文件与本任务基础 HEAD 一致。远端需沿用原 Protocol A 的 conda 环境、CUDA、GPU 及 RNG 合同。历史归档可通过各自 CLI 参数指定已有真实文件。需要原 seed100 与原 paired5seed、R03、R03-BCE、R04 归档以及原 Train/Dev-only 投影三件套。

```bash
conda activate m3ed_mmgcn
R05_HEAD=${R05_APPROVED_HEAD:?set the reviewed R05 commit SHA}
R05_DATE=${R05_APPROVED_DATE:?set the approved YYYYMMDD}
R05_BATCH=${R05_APPROVED_BATCH:?set the approved batch ID}
R05_ROOT="outputs/$R05_DATE/merc_v2_r05"
R05_MANIFEST="$R05_ROOT/manifests/batches/$R05_BATCH"
R05_JOB=(--approved-head "$R05_HEAD" --experiment-date "$R05_DATE" --batch-id "$R05_BATCH")
R05_HIST=()
r05() { python -B -m scripts.workflows.benchmarks.run_merc_v2_r05 "$@"; }
(
  set -euo pipefail
  test "$(git rev-parse --verify HEAD)" = "$R05_HEAD"
  git merge-base --is-ancestor e0e39ed24b8687aa20568ac52da11b61f8864fca "$R05_HEAD"
  python -B scripts/dev/check_workstream.py multidag
  r05 history-check "${R05_HIST[@]}"
  r05 real-structure-preflight "${R05_JOB[@]}" "${R05_HIST[@]}" --approve-real-preflight
  R05_STRUCTURE_SHA=$(sha256sum "$R05_MANIFEST/structure.json" | cut -d ' ' -f 1)
  r05 gpu-preflight "${R05_JOB[@]}" "${R05_HIST[@]}" --approve-real-preflight --structure-sha "$R05_STRUCTURE_SHA"
  r05 preflight-summary "$R05_MANIFEST"
)
```

如已有归档存于替代目录，将 `--original-archive`、`--paired-archive`、`--r03-archive`、`--r03-bce-archive`、`--r04-archive`、`--projection-dir` 的实际值放入 `R05_HIST`。预检以只读方式校验结构、Hash、对话、标签和原采样。真实特征 PKL 只走字节哈希。GPU 探针用合成输入复现首个 Dropout 签名和数学、在线、资源资格。两阶段的真实前向、优化器更新和五项 Test 计数均为零。成功默认回传 `preflight-summary` JSON 及结构、GPU 回执、源码、投影、历史 cohort 和采样带哈希。完整回执保存于批次目录。P95 超过 1.25× 写入 `review_issues` 供审核。失败保留 `state.json`、已有回执、`failure-*.json` 与标准错误。

## 正式执行与恢复

预检后由用户独立审批一个完整 R05 首筛。使用相同的目录、工作区身份及回执哈希。运行前确认状态为 `preflight_passed`。已存在同 ID 的 run 会拒绝再次启动。运行中的互斥锁沿用 R04。跨天恢复使用原日期和原批次 ID。

```bash
R05_PREFLIGHT_SHA=${R05_APPROVED_PREFLIGHT_SHA:?set the reviewed preflight SHA256}
r05 run "${R05_JOB[@]}" "${R05_HIST[@]}" --preflight-sha "$R05_PREFLIGHT_SHA" --formal-train-dev
```

中断后按原批次状态选择以下动作。

```bash
r05 status --experiment-date "$R05_DATE" --batch-id "$R05_BATCH"
r05 resume-training "${R05_JOB[@]}" "${R05_HIST[@]}" --preflight-sha "$R05_PREFLIGHT_SHA" --formal-train-dev
r05 resume-analysis "${R05_JOB[@]}" "${R05_HIST[@]}" --preflight-sha "$R05_PREFLIGHT_SHA"
r05 collect "${R05_JOB[@]}"
r05 verify "$R05_ROOT/analysis/batches/$R05_BATCH.tar.gz"
sha256sum "$R05_ROOT/analysis/batches/$R05_BATCH.tar.gz"
```

训练恢复使用已原子提交的最后完整 epoch，恢复优化器、RNG、采样游标和 Best。分析恢复读取已提交的结果和权重并复核身份。状态 INVALID 回审。成功归档中有训练轨迹、更新日志、Best/E30 预测、配对统计、plot-ready 表、图、资格、历史索引与原回执。取回该 `.tar.gz`、外层 SHA256 及最终 `state.json` 即可复核，权重、历史大包和数据留在原路径。
