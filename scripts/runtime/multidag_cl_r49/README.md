# R49 原划分冻结推理说明

只读内部诊断。先看 00_结果与缺项.md、status.json 与 inventory.csv。PARTIAL 表示有现场缺项。COMPLETE 要求全部 20 份权重依次完成三阶段。没有现场原规则复现就没有该方向的切换结果。R37 MELD 文本增强结果单独保存。外层 ZIP 另含 R16 原件的运行前后摘要。

## 范围与身份

- 按任务包 03 的 40 行固定任务生成 jobs.csv，只规范换行。原文件指纹及档案版本见 origin.json。checkpoints.csv 是 20 份检查点的期望清单，inventory.csv 记录现场实际值。seed 为 42、100、2024、2026、3407。S 为 no_prototype，M 为 np_adjacent_matched。两者保留文本及音视频辅助任务，去原型监督。只用原划分 Dev 选中轮，未混入末轮、去 Ses04 或其他对照。
- S 的种子 2026 来自 R18，其余取 R19。IEMOCAP M 取 2026 年 12 月 28 日的 R37 补实验。MELD M 取 R42 M1，S 复用 M0。MELD 任务清单的权重摘要和 R42 manifest 的 checkpoint_sha256 均为整个 best.pt 的 SHA-256。IEMOCAP 的期望摘要由 R37 manifest 独立补齐。权重按原始文件字节分两次复核，第一次做清点，实际读取时再校验后才以 weights_only 载入。完整训练状态严格匹配后按历史 deployment 接口生成冻结推理实例。
- 配置摘要与结果摘要分开。S 的配置包含版本、绑定、库、模式和种子，结果摘要取键排序后紧凑 JSON。M 的配置使用完整 identity，结果摘要取原始 result.json 字节。若旁证缺失，记录缺项，仍须满足已核对的归档清单、权重摘要、类别顺序和逐句预测检验。旁证存在但不一致则隔离。历史预警计数沿用 R42 manifest 原值。
- P0 先列全部缺失与异常。IEMOCAP 和 MELD 的独立投影分别验收。按训练和开发的对话 ID、完整 T/A/V 数组序列做跨划分精确查重。IEMOCAP 额外核对话语 ID 与演员重叠。MELD 仅用经指纹验证的 Train/Dev CSV 检查规范化后整段文本相同、单段内不同说话人名共用编码、同名多码、按首次出现编号差异及标签对齐。名称是资料字段，不能认证真实人物。遇明确跨划分重复或投影标签不一致停止该库。上游信息不足见 source_audit.md。
- 本次先核对历史 Dev 键，再把 CSV 字段与独立投影对照。原始 9 维编码已在投影阶段验证为 one-hot，当前核查其整数投影。Train 和 Dev 现场核查与分包摘要见 input_checks.json，未取得有效附加 CSV 时注明原因，不推断冲突数。
- 按 P0、P1、P2 执行，每个阶段先 IEMOCAP 后 MELD。单方向失败时其余权重继续。P0 在原批次、原特征、原模态可见性和原类别顺序下核对全 Dev 数量、真值与说话人位置摘要、正确数、未舍入 W-F1 误差不超过 0.000001 个百分点，以及完整预测类别向量摘要。P1 复用 P0，在同一组参数下仅切换查找规则。S 取本人最近一句，M 仅在本人已有发言时取紧邻上句。每段重置，无参照仍评分。三模态共用索引，任一端缺失则相应差分为零。图、来源分组和批次保持不变。eval、关闭 dropout，残差系数 0.5。每段开场预测必须一致。
- P2 每次从原生历史重新运算，每段至多改一处，不传递至下一目标。原批次内不同对话可并行。核对所有未触及的前缀与对话，逐批抽取目标单独重算。仅保留目标预测，其他话轮沿用原预测。IEMOCAP 每份 630 句，MELD 每份 554 句。全量完成才列拼接分数。真值只用于身份核验、评分和事后分组，不输入模型。local 是诊断，不是单次前向性能。

## 查表与复算

- scores.csv 和 classes.csv 按库、种子、训练和推理规则列完整开发集四项指标及类别统计。所有率均为百分数，差值均为百分点。score_summary.csv 汇总五种子。paired.csv 逐项作差，intervals.csv 报整库 W-F1 差值的均值、样本标准差、正差数和条件区间。缺配对时不补值。
- historical 是历史独立训练及选轮的两条原规则。global 是本次整段，local 是单话轮替换拼接。端点第一位为训练规则，第二位为推理规则。D_S = SS − SM，D_M = MS − MM，native = SS − MM，方向始终 S 减 M。native 与固定权重的两种差不可合并。历史比较不计入新推理次数。
- strata.csv 逐种子列四组与再次发言的子组。opening、later_first、consecutive、return 分别表示开场、之后首次、连续、换人后再次发言。P2 仅列 return 及其子组。IEMOCAP 的 changed 和 unchanged 按相对本人上句的标签变化划分。MELD 的 both_visible、S_only、M_only、neither 按当前句与相应参照句能否同时计算视觉差分划分。子组与 return 不叠加。只有 S 对、只有 M 对、都对、都错合计为 n，预测不同还包含双方错误且错到不同类别的情况。strata_summary.csv 为完整五种子的描述统计。
- dialogue_counts.csv 使用同库相同匿名对话键。只列非零混淆单元，缺单元为零，缺端点不视为零。运行 python -B reproduce.py . --out recomputed 只需 NumPy，即可重新生成五份核心统计表和 conclusions.json。条件抽样使用 NumPy default_rng(37001)，先抽完整对话再抽种子对，两侧及种子共用每次的对话样本。每个抽中种子重新汇总整库混淆统计，先差后平均，20000 次，2.5% 与 97.5% 线性分位数。区间不反映独立评估不确定性。
- 原始联合命中及分组来自现场评分，不可从两个单独混淆矩阵恢复。tables.py 的 strata 和 summarize 分别实现分层计数和统计。用 python -B -c "from tables import read,summarize; from pathlib import Path; d=Path('recomputed'); d.mkdir(exist_ok=True); summarize(d,read(Path('strata.csv')))" 可从逐种子分层表重算汇总。历史表由 history_check.py 在服务端按 plan.json 的注册摘要复算。若某库旧补实验 ZIP 缺失或不一致，该库历史列留空。现场原规则复现仍须核对配置、权重与完整预测摘要，以及正确数和 W-F1 百分数保留八位小数的联合摘要。缺少任何依据或不匹配就隔离。未从旧档取到分数时不报告与历史值的误差。
- 在独立分支工作树执行 bash scripts/workflows/benchmarks/merc_r49.sh 加完整提交号。运行时只读核对 Git 身份、冻结检查点和已有 Dev 资料。R37 复用同一评分函数，旧输出不动。R49 依次复算、预检和推理。输出见本次独立目录。运行前与完成后的 R16 文件只做 SHA-256 核对，不解码、不写入。环境与事件见 environment.json 和 events.json，源码及版本见 git_receipt.json 和 plan.json，核对包内校验可用 sha256sum -c SHA256SUMS.txt。任何缺项均不触发重训。Test HOLD，表 9 留空。
