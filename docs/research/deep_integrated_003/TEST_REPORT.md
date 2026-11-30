# DESIGN_003 本地测试报告

Windows Python 3.9.25，Torch 2.6.0+cpu，pytest 8.4.2。原 conda 环境可用，未安装依赖。隔离验证通过读取 `git archive HEAD`，再把候选运行源码、YAML 和测试逐路径叠加到 `tmp/`。Git 元数据只读。

| 实测命令或验证 | 结果 |
|---|---|
| `python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/deep_integrated_003` | 隔离树 20 passed |
| 上项加 `tests/models/multidag_cl/tav_full_audit_v1/test_original_dev_alignment.py` | 45 passed，16 个既有 matplotlib/pyparsing deprecation warnings |
| E1、PIL 历史合同、冻结 Fusion 和 GraphCore 定向回归 | 135 passed，1 failed，14 个 deprecation warnings。失败为旧 PIL guard，在纯 HEAD 同样复现 |
| CLI 连续训练与 E01 恢复，两轮、四臂 | 每批 8 次合成更新。两批采样、所有端点、诊断值、每步 loss/数值梯度及 RNG 摘要一致。另用 P-Track pytest 比较 optimizer 张量、模型张量和 RNG |
| CLI 竞争锁、重复启动、分析恢复 | 失败分支真实返回非零。只恢复分析后权重 SHA 全部一致，归档复验与重绘通过 |
| E1 与 D Stage B 独立认证 | 外包 SHA、E1 成员与预测复算、D Stage A 证书与 D0 原 TSV/Best/E30 跨包人口通过 |
| G4 历史源码闭包与 candidate 隔离 | 拒绝旧源码篡改及未登记文件，保护证实 |

测试记录见审核包内 `candidate_execution.log`、`isolated_receipt.json`、`HISTORY_RECEIPT.json` 和两份 SHA 清单。共享旧 PIL 测试的具体失败是 `test_certify_reuse_and_actual_setup_with_cpu_boundaries`，其旧 guard 对历史 E1 两个新增文件报差异。这个失败在候选叠加前复现。实际 C01/C07 历史文件已保留。

CPU 合成验收使用 T1024/A1582/V342 的独立随机 fixture，与正式数据的统计分布及真实 GPU 显存无关。V100 资源、真实投影读取、真实 F0/D0 权重严格加载和正式训练仍待后续授权与验证。Test 的 loader、forward、label、evaluation、selection 访问计数均为 0。
