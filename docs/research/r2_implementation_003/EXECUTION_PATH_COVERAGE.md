# 执行路径覆盖

| 路径 | 实际实现与验证 | 结论 |
| --- | --- | --- |
| `--help`, `plan` | 候选快照模块入口和正式 YAML，输出授权与预算锁 | CPU 合成准备 |
| `history-check` | 本地真实入口返回两个 A 历史归档的 `ASSET_UNAVAILABLE`，原历史认证器另由旧回归验证 | 实际 A 归档待授权远端认证 |
| `real-structure-preflight` | 真实审批缺失拒绝。`structure()` 合成同规格 100/4,830、20/980 和 210 批，坏投影字节和坏顺序均拒绝，另测零支持批。夹具 PKL 字节无法反序列化 | 已覆盖静态核心与拒绝，实际投影待远端 |
| `gpu-preflight` | 假批准 HEAD 被拒绝。CPU 运行共享数值、梯度、首更新签名和资源计时逻辑 | 真实 V100 数值、显存、设备身份待远端 |
| `smoke` ON/OFF | 实际 CLI 进入原模型、AdamW、训练保存、Fit/Dev、Best/E30、部署与归档。OFF 的更新和独立 V1 实现逐位比较 | CPU 合成 |
| `run` | 正式授权缺失时拒绝。正常训练分支通过同一个 `train_arm` 进行合成覆盖。正式入口还绑定 HEAD、投影与 GPU 回执 | 真实训练待独立批准 |
| `resume-training` | 停在完整 E1，再恢复至 E2。Best/Last 模型、AdamW、selector、采样、更新日志和相邻 RNG 与连续对照一致 | CPU 合成 |
| `resume-analysis` | 已提交 result 后注入发布失败。错误恢复入口被拒绝，分析重试复用相同结果并发布 | CPU 合成 |
| `status`, `collect`, `verify` | 查看状态、收集已提交归档及独立哈希验证。重复批次与篡改成员被拒绝 | CPU 合成 |
| 最终 Best 部署 | CPU 合成 Best 权重重新使用原 Dense/Scan/Step 阈值。未来正式 Best 仍须重做相对该权重的资格 | 真实 CHAIN04 留后续审批 |

旧回归覆盖 DESIGN_003、R01-R、R02-CS、Protocol B。运行日志与状态证明见 `evidence/`。每个合成归档都附完整 Fit/Dev 轨迹和材料 SHA。真实数据与 CUDA 路径均保留为待证。
