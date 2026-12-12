# AHR v1　数学、接线与身份

## 输入与前向

沿用无未来的批布局。有效掩码 v 为非空前缀，lengths 等于行和。有效说话人 int64 非负，每段最多两种 ID，槽 0 取首位说话人。A、V、T 顺序的 bool 可用性与 valid 和 active_modalities 求交。FP32 原特征有限，padding 精确零。标签只进训练及离线统计。类序 hap、sad、neu、ang、exc、fru。

|分支|输入|私有宽度|残差瓶颈|因子|
|---|---:|---:|---:|---:|
|A|1582|96|128|64|
|V|342|64|96|64|
|T|1024|160|224|64|

原 ResidualEncoder 生成 p 和 e，缺失分支置零。交互仍为 `q=Wq[ηTηA eT⊙eA ; ηTηV eT⊙eV]/√2`，不因单侧缺失改变分母。`x=[pA,pV,pT,q]` 宽 384。原 TrackCore 以严格过去邻接加自身做行平均。令当前 1 基位置 t，E_t 为按绝对槽放置的 x，K_tj 为 j≤t 时 1/t，余为 0。M₀=E，Mₗ=K Mₗ₋₁+0.1E，四层。P_t 把当前人槽移到前面。Rₗ=[Rₗˢ Rₗᵒ] 为 384×768，无偏。

- c₀=1，cₗ(t)=cₗ₋₁(t)/t+0.1。C=[x, R₁ˢ(c₁x), …, R₄ˢ(c₄x)]。C 的所有图块对实际 t 求值。
- H₀=0，Hₗ=(Σ_{j<t} Mₗ₋₁,j + Hₗ₋₁,t)/t。Mₗ,t=Hₗ,t+cₗE_t。U=[x,R₁P_t M₁,t,…]。S、O 首块为 0，其余各取 RₗˢHₗˢ、RₗᵒHₗᵒ。代回得 U=C+S+O。Dense 原路径一次求 U，C 函数式切同一 R 权重左半。Scan 右移前缀。Step 先读全部旧和，再累加 E、M₁、M₂、M₃。支持标志与数值为零分开维护。
- B(Z)=ReLU(W₂ ReLU(W₁Z+b₁)+b₂)。原 classifier[0:4] 两次调用，W₁ 300×1920，W₂ 300×300。AHR 取 d=B(U)−B(C)，SKIP 取 B(U)−0B(C)，LOCAL 取 0B(U)−0B(C)。控制乘零前检查有限。训练时在连续 [B,L,300] 的 d 上调用原 classifier[4] 一次，p=.4。最后 z=Ax+W₃D(d)+b₃，A 6×384 无偏，唯一 b₃ 来自原 classifier[5]。padding logits 归零，softmax 均匀，忽略损失。推理无需标签或辅助头。零严格过去时实数上 d=0，z=Ax+b₃。未使用阈值、截断、特殊分支或 detach。
- 原 objectives 对 v、ηT、ηAηV 独立求硬 CE 均值，总损失 L₀=CE₆+0.1 CE_T+0.1 CE_AV，空支持保留零梯度。原裁剪 5，AdamW lr .0005，β=(.9,.999)，eps 1e−6，weight_decay 0，foreach False，CL 关闭。Dev 选择最大未舍入 WF，再最小 CE，再最早轮。Fit 和 Dev 不消耗更新随机流。

## 梯度与初始化

设 g=v(softmax(z)−onehot(y))/N，h=D(W₃ᵀg)。则 dA=gxᵀ，db₃=g，dW₃=gD(d)ᵀ。对 Z=U,C 令 σ 为 +1,−1。r=ReLU(W₁Z+b₁)，δ₂=σh⊙1[B(Z)>0]，δ₁=W₂ᵀδ₂⊙1[r>0]，kᶻ=W₁ᵀδ₁。两支对 W₂、W₁ 的贡献为 δ₂rᵀ、δ₁Zᵀ，各自求和，偏置求和，重复调用共享参数。U=C 时同一目标的隐藏参数梯度和 dW₃ 消掉，可扰动历史仍有伴随。无历史梯度的实现会破坏这一点。

每层 dRₗ 为 kᵁₗ(PMₗ)ᵀ+kᶜₗ[cₗx,0]ᵀ。x 的直接伴随为 Aᵀg+kᵁ₀+kᶜ₀+Σ cₗ(Rₗˢ)ᵀkᶜₗ。Mₗ 的伴随从 PᵀRₗᵀkᵁₗ 开始，逐层经 Kᵀ 返传前层，0.1 残差返回 E，再取实际槽。交互乘积对其中一个因子的梯度乘另一因子和可见性，辅助项按各自支持叠加。原模块自动微分，未重写图或编码器。测试以独立矩阵幂算 dR，固定双分支手算伴随并做中心差分。

s=100 用原 DeepIntegrated003(PRODUCT)，其他登记 s 用 SeededTrack。CPU 私有共享流 s、图 100000s+301、尾部 100000s+303。最后 CPU fork_rng(devices=[]) 中一次构造 FP32 Linear(384,6,bias=False)，种子 100000s+311，原默认均匀界 1/√384。种子 100 的公共张量摘要 `757260cd290976fc0195252a2098a51ff8a3f2ccb85ef837ac9294725ad7bc26`，锚摘要 `723d40126a08d790053fa49d32be0328f74023ab974860959fdfc93de2c1e93e`。all_sha256 沿用历史字段表示公共树，锚另列。只认证原生构造对照，历史训练资产未认证。

## 调用图

```text
run_merc_v2_ahr.main → parser → execute → checked / lock → process
  plan → configuration → recipe + validate
  preflight → identity → freeze → prepare → make_runtime → audit_sampler
  run / resume-training → prepare → monitor → E1.train_arm
    OFF → CandidateRuntime(PRODUCT) → DeepIntegrated003
    ON  → AHRRuntime → make_model → new_model → AHRModel
    loader → original curriculum (off) → collate → CandidateRuntime.train_step
      diagnose (init) → AuditRuntime.forward_batch → AHRModel.forward
        PTrack._batch / _features → base.encoders → interaction_pairs → base.interaction
        build_causal_utterance_adjacency(self_loop=False) → relation_builder → TrackCore
        readout → current_view → paired_readout → CandidateOutput
      objectives → backward → clip → AdamW.step
    Dev / Fit → diagnose → selector → save_epoch → Last with embedded Best
    reload_model_checkpoint → endpoint_report → export_deploy → result.json
  analyze / resume-analysis → check_result → analysis.build → publish → verify
  collect / verify / replot → SHA + metric replay → sealed files / plots
  status → state.json
AHROnline(base holder)
  dense → AHRModel.forward
  PTrack.scan → TrackDeployment._current → AHROnline._scan_h0 → candidate.readout
  PTrack.step → _state → _current → AHROnline._step_h0 → candidate.readout → new StreamState
  observe → Evidence → details(evidence) in eval
```

## 结构与信任边界

1. 原工厂 OFF 保持类型、键与旧 runtime。协议 YAML 明确启用 AHR。CLI 默认 OFF，缺少开关的静态配置默认 OFF。实际启动要求显式合成模式，arm 仅 OFF/AHR/SKIP/LOCAL。配置原值与固定对象比对，拒绝未知键、隐式 bool/int 替代、漂移和额外系数。仅模型构造覆盖五种子，S00 runtime 只支持 100。
2. ON 训练/部署根元数据 ahr_train_v1 / ahr_deploy_v1，含 arm、seed、流、锚、损失、参照梯度、折叠标志、原元数据。另有 base._extra_state、base.* 和 anchor.weight。严格检查键集、形状、dtype、布局、有限、双级元数据后原位加载。Best 投影仅删 base.auxiliary_heads.* 并以合法部署元数据替换两级身份。LOCAL 合成保留整壳。参数张量本身的真实性靠外层摘要，单独 strict load 无法识别同形伪权重。
3. dense 和 scan 为 [B,L,6]，step 为 [6]。observe=True 返回原 Evidence，另用 details 做无写入重读。Step 观察先开 track_support。Session.start 计算权重摘要，advance 核 stream_id、序号、外部摘要、对象和参数版本。调用者须原子替换最新 Session 并串行同一流。旧快照自行重放、绕过版本计数的底层写入或跨进程重启需服务层处理，禁止缓存热迁移。
4. ahr_checkpoint_v1 绑定 runtime、数据摘要、人口、模型身份、训练配方和派生初始化。descriptor 固化外部身份、环境、源码、tape 摘要；journal 记录每步实际消耗及 epoch 链。恢复以本批已认证完整 Last 为准，恢复后深拷贝内嵌 Best。OFF 在新事务外层做快照隔离，原 runtime 文件与工厂不变。分析仅读已提交 JSON 并核验本地 checkpoint 文件摘要，无模型装载。ZIP 记录 25 个成员，双层摘要与表重算。
5. 仅可信本地合成批允许沿用原生 checkpoint 反序列化。反序列化前核来源和已保存收据。来源不明、旧版本、锁未交代、摘要链损坏或不完整的批次禁止自行接管。摘要仅检完整性，无签名能力。S00 没有真实资产输入选项。
