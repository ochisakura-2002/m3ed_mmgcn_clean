# 真实整链认证计划

本地读取两份已经登记的历史轻量归档，计算外层 SHA256，核验内部 manifest、原配方与源码、Best 选择记录、RNG 记录、采样 tape、逐话语键及三份权重的登记身份。seed100 的成对包重复条目用原包校验一次。历史文件引用见 `HISTORICAL_WEIGHTS.csv` 和合成审核归档内的 `archives` 回执。

另行授权后，V100 阶段依次执行以下门禁。

1. `preflight` 复核两份轻量归档、冻结源身份和权重 SHA，调用原 Train/Dev 投影校验器。投影须有 Train 100/4,830、Dev 20/980，沿用 Ses04 两位演员重叠的 Protocol A。CUDA 合成门禁使用两类原生 schema，保存设备到 CPU 的张量快照身份，以及数值、合法域、因果和状态证据。
2. `certify` 分别严格加载五个 Best 及部署字典，按原采样 tape 对齐 Dev，同一话语以 ID、对话、位置、说话人和真值为键。先校验重载 Dense 到原 CSV，再校验同批 Scan 和 Step。原 logits 元素误差或类别翻转阻断该种子，原记录及近边际诊断留存。各模式记录 ACC、W-F1、Macro-F1、UAR、分类混淆、长度/类别/边际切片及原始 logits。每种子 980 个有效目标，原曲线按归档来源回传。
3. `efficiency` 用已通过 seed100 认证的同一组权重对比 Dense/Scan，记录设备内输入及实际 B、L、有效长度。Step 测完整 128 轮，按每轮同步记录原始时间。归档 p50、p95、每秒有效目标、allocated/reserved 峰值、持久状态与环境。该口径覆盖输入特征到分类 logits。
4. `collect` 和 `verify` 绑定各阶段 JSON 文件 SHA、大小及最终状态，保留失败证据。原轻量归档、Train/Dev pickle 和 checkpoint 均保留在其登记位置。Test 五项计数保持 0，Protocol B 保持 DEFERRED，正式优化器更新 0。
