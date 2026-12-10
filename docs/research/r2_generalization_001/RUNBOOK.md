# Protocol B 运行手册

当前授权限于本地合成和远端预检准备。以下 Ubuntu 段供后续审批及授权后使用。以 R2-GENERALIZATION-001 为独立批次，全部路径相对于登记的 MULTIDAG 仓库根。

## Windows 合成复核

```powershell
conda activate m3ed_mmgcn
python -B scripts/dev/check_workstream.py multidag
python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/test_r2_generalization_001.py
$entry='scripts.workflows.benchmarks.run_merc_r2_generalization_001'
python -B -m $entry --help
python -B -m $entry plan
$batch=@('--synthetic','--experiment-date','20261210','--batch-id','smoke_new')
python -B -m $entry split-preflight @batch
python -B -m $entry run-inner @batch --stop-after 3
python -B -m $entry status @batch
python -B -m $entry resume @batch
python -B -m $entry collect @batch
python -B -m $entry verify tmp/r2_generalization_001/runs/20261210/merc_r2_generalization_001_synthetic/analysis/batches/smoke_new.zip
```

每条命令核对退出码。批次 ID 需独立。合成训练使用正式模型和同样的入口，步数网格用 1/2/3/4/5，输出在任务 tmp 下。

## 远端准备与双预检

先评审 REQUIRED_MODIFIED_FILES.txt，人工按清单暂存，确认 staged 清单与 git diff --cached --check，人工 commit/push。Ubuntu 登记仓库按批准的完整 SHA 执行 fetch 和 fast-forward-only 合入，逐条检查退出码。使用原 m3ed_mmgcn 环境和授权的单 V100，Python 3.9.25、Torch 2.6.0+cu118、24 Torch 线程。环境与 V1 历史回执逐项比对。

```bash
conda activate m3ed_mmgcn
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B scripts/dev/check_workstream.py multidag
git --no-pager rev-parse HEAD

APPROVED_HEAD='<approved full SHA>'
DATE='<YYYYMMDD>'
ID='<new batch ID>'
entry=(python -B -m scripts.workflows.benchmarks.run_merc_r2_generalization_001)
batch=(--formal --approved-head "$APPROVED_HEAD" --experiment-date "$DATE" --batch-id "$ID")

"${entry[@]}" split-preflight "${batch[@]}"
"${entry[@]}" gpu-preflight "${batch[@]}"
"${entry[@]}" status "${batch[@]}"
```

按实际位置可加入 --projection-dir、--original-archive、--paired-archive。默认投影是 ../data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1，默认两个档案是 outputs/20261130 下的 DESIGN_003 original 和 paired5seed 轻量归档。所有相关命令复用同批文件。前缀为 outputs/${DATE}/merc_r2_generalization_001。先提交 manifests/batches/${ID} 中的 split_preflight.json 和 gpu_preflight.json 回审。静态预检认证 PKL/CSV/JSON、角色和全部拟合采样带。GPU 预检认证 V1 历史初始化、环境、真实长度上界、磁盘与显存，并用合成特征执行原 L0 前反向、诊断参考、前缀和未来检查。两项预检的优化更新与真实推理均为零。

## 正式训练与评价单独获批之后

将 PREFLIGHT_SHA 设为 GPU 回执内部返回的 sha256，实际 ZIP 的 SHA 是独立校验值。首次执行使用原批次，可选择独立事务或一次执行。失败保留状态、错误和已提交进度。

```bash
PREFLIGHT_SHA='<approved gpu_preflight.json sha256>'
gate=(--preflight-sha "$PREFLIGHT_SHA" --authorize-training --authorize-evaluation)

"${entry[@]}" run-inner "${batch[@]}" "${gate[@]}"
"${entry[@]}" lock-budget "${batch[@]}" "${gate[@]}"
"${entry[@]}" run-outer-fit "${batch[@]}" "${gate[@]}"
"${entry[@]}" evaluate-and-diagnose "${batch[@]}" "${gate[@]}"
"${entry[@]}" collect "${batch[@]}"
"${entry[@]}" verify "outputs/$DATE/merc_r2_generalization_001/analysis/batches/$ID.zip"
```

连续或恢复入口为 resume 加同一 batch 和 gate。先以 status 检查进程与最近提交步骤，完成的轨迹和视图会校验后复用。状态失败时检查 events 和对应 progress.json。批次使用 OS advisory lock，勿删除锁文件。身份失败要回审。发生代码或数据变更时，不能沿用旧回执和旧锁定成品。

远端权重留在 runs/${ID} 的 inner、outer 子目录。分析归档为 analysis/batches/${ID}.zip。回传 ZIP、核验回执的 SHA256、两份预检及对应日志。使用既有授权方式从同一服务器传回该路径。
