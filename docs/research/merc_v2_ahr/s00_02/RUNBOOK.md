# 数值门禁调用与接入边界

## 本地复现

工作区已有经批准的 S00-01 原件和本机合成 Best 时，使用 m3ed_mmgcn 的 Python 3.9.25、torch 2.6.0+cpu、单线程。没有模型路径、数据路径、真实模式或训练参数入口。回传包省略原件与 .pt。单持增量包可直接检查 evidence/numeric.json 与各 CSV。复现必须另用新批名，以下示例不会复用原目录。

```powershell
$env:GIT_OPTIONAL_LOCKS = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B scripts/dev/check_workstream.py multidag
if ($LASTEXITCODE -ne 0) { throw 'workstream' }
$py = Join-Path (Split-Path (Get-Command python).Source) 'envs/m3ed_mmgcn/python.exe'
& $py -B -m scripts.runtime.multidag_cl_v2_ahr.numerical_gate --synthetic --batch-id review02 --assess ordered
$gateCode = $LASTEXITCODE
if ($gateCode -ne 0) { throw "Numerical gate refused ($gateCode)" }
```

已激活该环境时直接用其解释器。上面最后一条检查在当前状态将拒绝。`--assess native` 为旧 AHR，`--assess ordered` 为试验 Step。两者都会保留同一完整原生对照、匹配 V1 壳、整批及真前缀，不存在只验较容易子集的 CLI。原始 S00-01 合成工作流未改变，旧 CLI 的 preflight 只签合成训练描述符，无法签发此门的结果。

- 工作目录相对路径 `tmp/MERC-AHR-S00-02/<batch-id>/`。新目录独占创建，重名或路径不安全拒绝。正常测量写 numeric.json 和 status.json。校验目录、输入、原始见证、环境或计算异常时非零退出，可能没有完整结果。不得复用其他批次的成功状态。
- 0 要求当前所选路径的完整数值证据通过。2 表示不合格、参数错误或身份/执行异常。消费者还必须校验 JSON 的范围、路径、证据摘要及独立状态，不能只看进程返回成功。当前两条路径均 HOLD。合成训练和分析状态沿用 S00-01，对在线状态没有授权作用。
- 入口对固定父包和内嵌描述符核身份，限定唯一已登记合成 Best。对将反序列化的同一份内存字节核 SHA。真实资产不可接入。代码和数据身份详见 SOURCE_CLOSURE.json，测试命令见 REGRESSION.txt，最终门禁日志见 FINAL_GATE.txt。

## 工程 API

`observe(dense, adapter, inputs)` 要求原训练树 eval 的 Dense 接口和同权投影适配器。返回逐层观测及有效索引。`compare(paths)` 计算相对于原 Dense 的逐元素误差。`require_native(report, targets)` 按实际人口强制检查每个有效输出、概率、Argmax、四层系数以及四个累计层的归一状态，同时检查分层计数和原始和覆盖。缺项、异常或不完整报告一律拒绝。`certify_batch(dense, adapter, inputs)` 整合上述调用，不允许调用方仅传旧 CHAIN04 required_pass。`evaluate_suite` 汇总当前固定合成资格，要求两种权重、12 个主对照和 100 个前缀，另验 2048 轮压力、FP64 与零历史。原始和另发 WARN。真实 Step 与固定 x 任一强制项失败都不会因另一路通过而被抵消。

对未来另批接入层的要求如下。

1. 准入前先核协议、真实身份和同权训练/部署映射。为预检与正式 Best 分开绑定来源、阶段、设备、代码摘要、权重、输入人口及掩码顺序。封闭每个应有批次和前缀清单。先确认目标设备可用的原生入口，OrderedCPU 对非 CPU 主动拒绝。
2. 将已授权调用的当批纯模型输入交给 certify_batch，保留原训练树 Dense 作为单独参考，对同一合法在线前缀另外核验无其他对话时的原 Dense。干预或对照输出不得替代原生状态。所有必需批次、完整性、时序、隔离、资源和实际状态门均过后才允许在对应阶段盖章。该封闭合成 evaluate_suite 不适合作为真实人口清单。任何缺项、异常、非零码或原生路径失败都必须阻断。原始和 WARN 需明确审核。
3. 保持训练完成、分析发布和在线数值资格三个字段独立。禁止把旧批的 COMMITTED、PUBLISHED、测试通过数或合成收据转换为真实批准。S01 需要另行设计实际接入与签发逻辑。本次未启用真实加载、正式训练、预检、远端或服务调用。

## 证据导航

- evidence/numeric.json 为最终 CLI 实际输出。models 下 initial、synthetic_Best 各有 cases 与 prefixes，分 v1、native、ordered，再分 scan、step、fixed_x。每个 errors 条目含元素数、超界数、比例、max、P50/95/99、最大容差比、首异常。缺失首异常为 null。以原始 JSON 为准，索引均从 0 起。归一状态首异常轴为展平有效行、缓存层、槽、通道。M/H 观测轴为行、槽、通道，层号在字段名。
- SUMMARY.csv 仅 Step。BATCHES.csv 覆盖 112×3×3 组路径，model_status 是该模型对整组测试的判定，逐路线看对应计数列。PREFIXES.csv 对照同一前缀的 Step 一致性和两种原 Dense 之间的区间。WITNESSES.csv 保留全部 57 行归一超界，含两套旧 15 项及试验 27 项，重叠不可相加作独立统计。
- LAYERS.csv 便于筛选常规批与失败前缀，未失效前缀的逐层细节同样完整保留在原始 JSON。COORDINATES.csv 跟踪原 3 个输入坐标的特征形成与隔离干预，关心归约与非线性各自作用时，另读 dev1.native.isolation。
- SUBSET_SUPERSEDED.txt 是增补前缀前的真实探索记录，其局部成功已被最终完整门否决。未删除原记录，不能用于放行。
