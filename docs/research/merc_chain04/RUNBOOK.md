# CHAIN-04 运行手册

在 MULTIDAG 工作区根目录运行。Windows 使用现有 `m3ed_mmgcn` conda 环境。以下命令只使用 CPU 合成夹具。

```powershell
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
$chain04 = 'tmp/MERC_CHAIN_04_INTEGRATION_CERTIFICATION_001/cpu_attempt'
python -B -m scripts.runtime.multidag_cl_chain04.cli synthetic --out $chain04
python -B -m scripts.runtime.multidag_cl_chain04.cli status --out $chain04
python -B -m scripts.runtime.multidag_cl_chain04.cli collect --out $chain04 --archive "$chain04.zip"
python -B -m scripts.runtime.multidag_cl_chain04.cli verify --archive "$chain04.zip"
```

如已持有两份轻量历史归档，可把以下命令的两个路径替换为该机上的归档位置。该命令仅核验归档、源码身份和登记表。

```powershell
python -B -m scripts.runtime.multidag_cl_chain04.cli archive-audit --out $chain04 --seed100-archive <seed100.tar.gz> --paired-archive <paired5seed.tar.gz>
```

## 审核后由用户执行的 V100 认证

同步范围以审核包的 `SOURCE_MANIFEST.json` 中 `added` 为准。文件的 LF 字节和源身份由 CLI 核验。历史代码及配置依赖以审核包记录的冻结身份为准。使用已获批准的 Ubuntu 工作区和历史 conda 环境。以下命令是审核后的运行顺序，当前交付为 Windows CPU 验收。

```bash
python -B scripts/dev/check_workstream.py multidag
chain04=outputs/20261203/merc_chain04/reports/batches/chain04_v100_attempt01
python -B -m scripts.runtime.multidag_cl_chain04.cli preflight --out "$chain04" --authorize-real
python -B -m scripts.runtime.multidag_cl_chain04.cli certify --out "$chain04" --authorize-real
python -B -m scripts.runtime.multidag_cl_chain04.cli efficiency --out "$chain04" --authorize-real
python -B -m scripts.runtime.multidag_cl_chain04.cli status --out "$chain04"
python -B -m scripts.runtime.multidag_cl_chain04.cli collect --out "$chain04" --archive "$chain04.zip"
python -B -m scripts.runtime.multidag_cl_chain04.cli verify --archive "$chain04.zip"
sha256sum "$chain04.zip"
```

实际认证日期可替换输出路径日期。历史归档默认读取原 analysis/batches 位置。若实际持有位置不同，对三条远端子命令传同一组 `--seed100-archive` 与 `--paired-archive`。真实投影固定为工作区父目录下经登记的 `data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1`。15 项权重路径和 SHA 见 `HISTORICAL_WEIGHTS.csv`。Last 只读取文件哈希。Seed100 用原 seed100 Best，五种子归档中的 seed100 为复用记录。

成功的远端状态为 `REMOTE_CERTIFICATION_COMPLETE`。preflight 验证历史包、当前冻结源码、投影及 15 个权重文件身份，执行合成 CUDA 门禁。certify 对五个 Best 分别严格重载，复算每种子 980 条 Dev 预测，写入原历史曲线引用及逐条对照。efficiency 使用已认证的 seed100 Best，在设备内比较 B1 L128、原 Dev tape 的 B16 批次及 L128 Step，按 20 次预热、100 次重复保存原始时间样本和峰值。计时从设备上的输入特征开始。

成功回执可在同一目录复用。中断后先用 `status` 查看已完成阶段，确认前一进程退出后可重跑未完成阶段。若留下 `.stage.lock`，先核对其中 PID，再用新 attempt 目录保留旧现场。已有失败回执、代码更新或环境变化时选用新的 attempt，旧证据留在原目录。可对不完整或失败 attempt 执行 collect 与 verify，归档完整性和科学阶段状态分别显示。实际成功归档和 SHA 由用户回传给 GPT 审核。所有流程的 optimizer 更新为 0。Test HOLD，Protocol B DEFERRED。
