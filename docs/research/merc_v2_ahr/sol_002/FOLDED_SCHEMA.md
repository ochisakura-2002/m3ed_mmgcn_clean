# AHR 折叠部署 schema

`ahr_folded_deploy_v1` 只用于 AHR 推理。算法标识为
`astra04_w1_relation_fp64_cpu_once_fp32_v1`。

转换从已认证的 FP32 原生训练树读取权重。关系读出按当前说话人和另一说话人拆列，
与首层的对应块在 CPU 上做 FP64 点积，每个结果只转回 FP32 一次。产物只保存
`identity` 和 `weights`。前端复用原残差编码器与交互，尾部保留第二层、唯一
`b3` 和原当句锚。原生关系读出、辅助头和原首层的后四块不进入部署文件。

| 权重 | 形状或来源 |
| --- | --- |
| `encoders.*`、`interaction.*` | 原 P-Track 前端 |
| `readout.current.weight`、`readout.current.bias` | `[300,384]`、`[300]` |
| `readout.same`、`readout.other` | 各 `[300,1536]`，内部列依层 1 至 4 |
| `readout.hidden.*`、`readout.output.*` | 原第二、第三仿射层 |
| `readout.anchor.weight` | 原无偏 `[6,384]` 当句锚 |

部署载荷为 1,608,694 个冻结 FP32 参数。Step 有 2,156,520 矩阵 MAC。四层、两槽、384
维的 FP32 主累计状态占 12,288 bytes。计数、说话人 ID、可选支撑位和临时计算张量另计。
Scan 和 Step 共用折叠读出。Scan 用排他前缀计算严格历史。Step 读取旧累计，再提交本轮
写入。相对槽按当前说话人交换，首见顺序及合法输入由 P-Track 校验。

`identity` 锁定 schema、算法、arm、seed、源训练 schema、原 checkpoint SHA256、
原参数 SHA256、折叠参数 SHA256 和作用域。作用域包含 `synthetic_initial`、
`synthetic_checkpoint` 和 `formal_best`。产物文件的 SHA256 在外层回执里。严格装载
需要可信外层 SHA256 和预期 identity。装载验证键、形状、FP32、有限性以及参数哈希。
原生训练树的装载入口会拒绝折叠参数。

合成资格独立回执为 `ahr_v100_folded_synthetic_v1`。回执绑定新 HEAD、动态源码闭包、
同批训练计划、V100 环境、未折叠 HOLD 父回执和两组合成权重的折叠产物。原始时间序列
重新计算三组 P95。每组都需通过 1.25，并复核原生 B16/L128 反向和余量。
正式 `best-online` 有独立批准，认证原生 Best 后生成并重载 `best.folded.pt`，以
原生训练树 Dense、原 Best Dev 输出和 V1 参照完成资格及落盘。部署消费者可调用
`best_online.load_qualified_best` 检查批准的 Best 回执、原 checkpoint 和部署产物。
