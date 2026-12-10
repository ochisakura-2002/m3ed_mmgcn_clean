# V2-R03 测试报告

Windows Conda `m3ed_mmgcn`，Python 3.9.25，Torch 2.6.0+cpu，CUDA 不可用。测试期间不改科学配置。环境中的 Matplotlib/Pyparsing 产生 14 条旧弃用告警。

| 验收 | 实际结果 |
| --- | --- |
| `python -B -m pytest -p no:cacheprovider -q tests/models/multidag_cl/v2_r03` | 11 passed |
| DESIGN_003、R01-R、R02-CS、Protocol B 专项 | 61 passed，使用 `--import-mode=importlib`，并将 pytest 临时目录创建方式重定向到仓库任务目录以绕过 Windows ACL 环境问题。未改变旧测试与系统权限 |
| 新增 Python 源 | 实际模块加载及逐文件编译检查通过，快照与当前白名单源 SHA 相同 |
| 隔离候选 CLI | `--help` 与 `plan` 通过。ON、OFF 各两次实际合成优化更新。第三批在 E1 停止，恢复到 E2，状态为 `complete`。`collect` 与 `verify` 回读通过 |
| 连续对恢复 | Best/Last 模型摘要、AdamW 状态、selector、采样、更新数值和 RNG 逐项一致 |
| 分析恢复和负向门禁 | 注入分析发布中断后恢复成功。拒绝重复批、错恢复命令、未批准命令、错 HEAD、错 tau、错 tape、错投影及档内篡改 |
| 数值及隔离梯度 | 独立 FP64、最强竞争者切换、边界、单目标位置梯度、全无历史与 OFF 等价通过。数值回执另列 Argmax 变化与最大误差 |
| 真实与 CUDA | 未执行。A 归档在本地默认路径不可用，真实静态与 V100 预检留待批准。五项 Test 计数为零 |

相关回归先遇到旧测试同名模块的导入冲突，启用 importlib 后遇到 Windows 临时目录 ACL。最终复跑只重定向 pytest 临时目录工厂到任务专用目录，所有选择的旧测试正常执行。专项与回归原始终端输出见 `evidence/R03_PYTEST.txt` 和 `evidence/RELATED_REGRESSION_PYTEST.txt`。`evidence/SYNTHETIC_RESUME_COMPARISON.json` 记独立进程结果对照。三份合成分析包和各自运行回执都纳入交接 ZIP。
