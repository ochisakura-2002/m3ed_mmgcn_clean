# R2-DIAGNOSIS-IMPLEMENTATION-005 合成资格

Windows 的既有 `m3ed_mmgcn` 环境运行。Python 3.9.25、PyTorch 2.6.0+cpu、SciPy 1.13.1、threadpoolctl 3.6.0、pytest 8.4.2。

| 本地命令 | 结果 |
| --- | --- |
| `python -B scripts/dev/check_workstream.py multidag` | PASS，HEAD 与批准 base 一致 |
| `python -B -m scripts.diagnostics.experiments.merc_r2_diagnosis_005 plan` | PASS |
| `python -B -m scripts.diagnostics.experiments.merc_r2_diagnosis_005 synthetic-check --junit <path>` | 11 项通过 |
| `python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/test_r2_generalization_001.py` | 既有 Protocol B 合成回归 5 项通过 |
| `python -B -m scripts.diagnostics.experiments.merc_r2_diagnosis_005 asset-check` | 预期 HOLD，正式 ZIP 及投影文件本地未找到 |

专项 tests 使用四个假 Session。角色和 tape 由原 Protocol B 代码生成。假 U30 checkpoint 使用原 checkpoint schema 与合成初始化状态。专项运行核对了实际第二个 LayerNorm 的 hook、FULL 私有块对齐、缺失清零与 padding、评估行扰动时训练 scaler 不变，以及六类顺序。独立 PyTorch autograd 逐项比对两档 Logistic 的 FP64 目标值和梯度。配对 Bootstrap 的选定重复与逐话语重复参考互相复核，零分母样本保留空值。专项合成批次触发 32 次读出求解并通过归档重算。

失效用例覆盖缺失外折、归档和权重摘要不匹配、checkpoint 内部 step 不匹配、strict load 缺键、投影 SHA 不符、跨协议行或重复 OOF、非零 Test 计数、求解预算耗尽和失败证据保留。专项的真实推理、真实拟合、真实 V1 更新及 Test 五项计数均为 0。已有 Protocol B 回归另外在合成张量上运行原训练和恢复路径。

真实四折权重、真实预检回执与远端环境待查验。交付内含合成 JSON 摘要和 JUnit、Protocol B 合成回归摘要、资产 HOLD 回执。合成得分不作科研判断。
