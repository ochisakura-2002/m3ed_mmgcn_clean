# R2-DIAGNOSIS-IMPLEMENTATION-005 运行手册

当前交付停在 GPT 工程审核，授权覆盖本地合成资格和远端准备。以下 Ubuntu 命令供各阶段获批后执行。使用登记的 MULTIDAG 仓库根及已有 Python 环境。需要 PyTorch、NumPy、SciPy、PyYAML、threadpoolctl，本地合成检查另需 pytest。

## 本地复核

```powershell
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
$entry = 'scripts.diagnostics.experiments.merc_r2_diagnosis_005'
python -B -m $entry plan
python -B -m $entry synthetic-check
```

检查每步退出码。合成端到端使用独立假对话和 U30 容器格式，容器中的状态由合成初始化构造。专项覆盖 32 次 Logistic 求解和结果归档重算。由 `--junit <path>` 可保存测试明细。

## Ubuntu 资产检查和真实预检

按 `GIT_WHITELIST.txt` 人工审查和同步新增文件。以批准 base `c35f900297272f739eed06b8c5e4e355c3545ae6` 为祖先，记录同步后审核通过的完整实施 HEAD。执行以下命令前，分别将变量设为登记 HEAD、新批次日期和 ID。每条命令成功后再继续。

```bash
set -e
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
git --no-pager rev-parse HEAD
APPROVED_HEAD='<审核通过的完整实施 HEAD>'
DATE='<YYYYMMDD>'
ID='<新批次 ID>'
entry=(python -B -m scripts.diagnostics.experiments.merc_r2_diagnosis_005)
batch=(--date "$DATE" --batch-id "$ID")

"${entry[@]}" asset-check
"${entry[@]}" real-preflight "${batch[@]}" --approved-head "$APPROVED_HEAD"
```

默认资产路径在 `probe.yaml`。同一批资产如已搬迁，可对 `asset-check`、`real-preflight` 和后续 `run` 一致传入 `--archive`、`--run-dir`、`--projection`。四个 `outer/Ses01…Ses04/u30.pt` 和同目录 `complete.json` 必须匹配官方归档。缺少任一折按 HOLD 回传对应路径、预期 SHA256 和错误。预检读取认证投影，构建 Train 人口，复算角色和采样带，认证历史 FULL 行，并在 CPU 上 strict load 四个权重。预检的真实 encoder 前向、Logistic 求解和 V1 参数更新均为 0。

成功先回传一行 JSON，包含 `preflight_sha256`（内部封印）和 `receipt_file_sha256`（文件摘要）。回执在 `outputs/$DATE/merc_r2_diagnosis_005/manifests/batches/$ID/preflight.json`。失败时回传对应 `*_failure_*.json` 或 `asset-check` 的 HOLD JSON。CPU 资源门禁检查当前可用内存、输出盘空间与原生线程池。

## 另行获批后的正式诊断

使用同一批次及真实预检回执的内部 `preflight_sha256`。该参数绑定获批的资产与源码。运行重新核对回执、HEAD、输入 SHA、人口和角色，再在 CPU 导出四组私有块并拟合探针。每个批次只接受一次执行尝试。求解失败时保留 `runs/$ID/solver_records.json` 及 `run_failure.json`，批次保持 HOLD，等待回审。

```bash
PREFLIGHT_SHA='<审核通过的 preflight_sha256>'
"${entry[@]}" run "${batch[@]}" --approved-head "$APPROVED_HEAD" \
  --preflight-sha "$PREFLIGHT_SHA" --authorize-real-probe
"${entry[@]}" collect "${batch[@]}"
"${entry[@]}" verify "outputs/$DATE/merc_r2_diagnosis_005/analysis/batches/$ID.zip"
```

回传成功 JSON 和验证后的诊断 ZIP。ZIP 包含完整 OOF 和六类 logits、求解及逐轮封存回执、各折和合并统计、配对对话 Bootstrap、源与资产身份以及 H1/H2/H3 裁决。按回传 JSON 的 `archive_sha256` 校验传输。

## 判读

以 pooled W-F1 为主，同时看 ACC、等权 Session、各折和留一 Session 的方向。固定主档 λ=0.001。任一组未达到稳定正增量，或两组差值 G 达到预登记正向门槛时，运行全部 16 个 λ=0.0001 求解并列报告。这一保守触发用同一批表示，求解总计最多 32 次。资格、浮点或求解失败进入 HOLD。

G 是两个读出增量的差。结合 T1024 与 pT160 的底线、6d+5 坐标数、拟合权重范数及收缩敏感性、两文本臂共同正确人口、共同修复与损害、预定类对和 Session 的异质性判读。权重范数和固定 λ 的敏感性提供容量语境，有效自由度仍未估计。H3 的 FULL 错例净修复与 FULL→pTAV 四格同时报告。后者给出 FULL 已正确但 pTAV 改错的规模，并能看到整体净值持平、净改善或净退化。零分母保留空值和原因。区间仅反映固定四外折中按整段对话抽样的变异。给定特征的上游训练、未来上下文和转写来源按研究包 04 的证据边界解释。Protocol A 原晋级规则继续适用。
