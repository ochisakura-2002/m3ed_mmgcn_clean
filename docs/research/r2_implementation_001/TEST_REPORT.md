# 本地测试报告

Windows、Python 3.9.25、PyTorch 2.6.0+cpu、pytest 8.4.2，使用现有 `m3ed_mmgcn` 环境。合成等价验证使用 `atol=1e-6`、`rtol=1e-5`。未安装依赖。

| 验收 | 结果 |
|---|---|
| 候选＋V1 DESIGN003＋配对 V1 行为回归 | **47 passed, 1 skipped**。其中候选 16 项，跳过为历史套件的已有正式资产条件。 |
| 原 007 ECML 定向独立回归 | **7 passed**。 |
| 原 006 PM 定向独立回归 | **5 passed**。 |
| 生产模块入口合成 CLI | 2 epochs、2 次实际合成 AdamW 更新；Best/末轮同口径复核，重新读取分析包 PASS。 |
| 独立源码快照及接口 | 从 HEAD 取 149 件未改依赖，叠加 8 件候选代码/配置。实际核对 127 个直接跨模块符号。快照中的 CLI help、plan、1 epoch 合成 run 和归档回读均通过。 |
| CPU 严格过去及流式 | 128/33 异长合成批，混合缺失，最大 logits 绝对差约 $8.94\times10^{-8}$，类别一致。前缀追加、后缀扰动与固定双来源通过。 |
| 数学与分路梯度 | 正交、坐标重构、原随机张量、gate 上界、真 pair 掩码、AV 零初始化和第二步梯度、三种路径、分母与阶段边界通过。 |
| 恢复 | 连续 3 轮 vs 完整第 1 轮后恢复，最后状态、optimizer、torch RNG、选点、采样带及指标逐项一致。拒绝损失日程错误的 checkpoint。 |
| 导出 | CLI 真实合成运行生成表和 PNG/SVG，反读校验和、重算端点、同批拒绝覆盖。发布的 analysis 目录可恢复生成归档。配对样本核对 R=2、D=1、净值 1。 |
| 历史 | `history-check` 返回 3/ASSET_UNAVAILABLE，错误 SHA 返回 4。真实归档内容和原 980 条配对尚未运行。旧只读冻结源码门禁已通过。 |

采用 `python -B -m pytest` 等效入口。Windows 本地在新 UUID `tmp/` 路径上，通过 pytest 进程启动包装将该路径下 `Path.mkdir(mode=0o700)` 改为继承工作区 ACL 的创建方式。测试及生产代码本身未修改 ACL。使用 `-p no:cacheprovider --import-mode=importlib`，并将 006、007 各自单独运行，避免旧闭包把其他 suite 的生产模块当作自身依赖。Matplotlib 的 pyparsing deprecation warnings 为环境现象，图表已生成和回读。

pytest 的三组实参分别为 `tests/models/multidag_cl/v2_r01_r tests/models/multidag_cl/deep_integrated_003 tests/models/multidag_cl/deep_integrated_003_multiseed`、`tests/models/multidag_cl/design007_ecml` 和 `tests/models/multidag_cl/design006_pair_moment`。均使用 `-q`、独立 `--basetemp`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 和 `MPLBACKEND=Agg`。CLI smoke 的绝对差实测为 `8.940696716308594e-08`。

最终直接 CLI 运行目录为 `tmp/r2_implementation_001_runs/20261209/merc_v2_r01_r_synthetic/`，批次 `r2impl_cli_final`。分析归档 SHA256 为 `2bfbb6c00d5b13bd967aef274b09c85c4873b4e86531e508577fc76871e7841f`。合成指标只用于验证生命周期，不参与科研判定。

真实预检、实际设备耗时、CPU/CUDA 数值一致性、真实特征因果可见性与分类提升尚未验证。Test 五项访问计数为 0。
