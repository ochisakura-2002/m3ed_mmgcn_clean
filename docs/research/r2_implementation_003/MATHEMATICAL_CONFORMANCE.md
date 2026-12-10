# 历史分解与数值资格

`representations()` 调用 Protocol B 同一可微 `split_history`，输入为冻结 V1 原 forward 的 `layer_states[0]`、有效 mask 和实际说话人 ID。每层保留两槽绝对消息，先计算前缀和，再加本处上一层过去项，最后乘原位置分母倒数。当前系数递推使用原初始残差。

```text
M_l = K M_(l−1) + 0.1X
c_0(t) = 1
c_l(t) = c_(l−1)(t)/t + 0.1
P_0(t) = 0
P_l(t) = [sum_(j<t) M_(l−1)(j) + P_(l−1)(t)]/t
```

每层把当前与同人严格过去送入读出左半权重，把他人严格过去送入右半权重。首个块中 `Rc=h0`，`Rs=Ro=0`。比较 `Rc+Ro+Rs` 和原 1920 维表示，前提是原有效前缀、说话人槽、时间位置、availability 和分母全部保持。原主 FULL 直接使用 V1 forward。

独立参考用 Protocol B `reference_history` 的 FP64 矩阵多项式，按源列拆分同人、他人、自项。六类参照与 FULL 由双精度原 MLP 求得。独立 CE 使用 `logsumexp−gold`，竞争类别逐例排除真类。FP64 和 FP32 的 `b<=0` 分支一致性独立检查。边界精确行为通过受控 logits 验证。

原 Protocol B 分解容差为 `atol=8e-6, rtol=3e-5`。独立快照探针最大绝对误差 `3.58e−7`，原 FULL、确定性重组 FULL、参照和 v 的 Argmax 变化各为 0。`evidence/CPU_QUALIFICATION.json` 给出四层绝对槽及三个来源、1920 维重组、两项损失和各 logits 的实测误差。128 话语合成前缀独立覆盖于专项用例。

合成 Best 的 Dense/Scan/Step 通过原 CHAIN04 强制判定。ON 连续与恢复的 Step 各有一个原生 `h0` 元素超出中间张量诊断界，原 logits、Argmax、状态强制门禁均通过。OFF 的全部原生张量诊断达界。具体超界统计留在原部署探针回执，分解容差未改动。

分解读出在整张 padded 网格执行。两个辅助 MLP 只计算有合法同人前驱的有效目标。当前实现沿用 Protocol B 三次读出，每次对 768 维拼接调用原 Linear。对于 `B×L` 网格与 `G` 个辅助目标，前向新增线性层 MAC 上界为 `4×3×768×384×B×L + 2×(1920×300+300×300+300×6)×G`，另含前缀、索引、损失和反传。V100 实际耗时与显存待获批预检。
