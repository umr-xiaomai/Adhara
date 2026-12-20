# Project Adhara（`Adhara-SRG` — Self-Routing Graph, v3.0）

[English](README.md) | [架构总览](ARCHITECTURE.md) | [完整数学规格书](docs/ADHARA_SRG_SPEC.md) | [项目历史与演进](docs/ADHARA_HISTORY_ZH.md)

**Adhara-SRG（v3.0，commit `f827885`）** 是一套从零构建、纯 PyTorch 实现的 **无层叠自主路由图（Self-Routing Graph）与可在线非零扩容基础架构**。项目严格遵守零预训练权重、零外部大模型与分词器库、零第一方正则表达式、零内置规则/知识表、默认零对话历史的工程底线。

> **历史版本说明**：基于传统分层结构的经典 `Adhara 2` 与 `Adhara 2.5` 均已完整归档于 Git 标签 `v2`、`v2.5`、分支 `release/adhara2` 以及 [docs/ADHARA_HISTORY_ZH.md](docs/ADHARA_HISTORY_ZH.md)。当前主干为彻底移除固定层叠结构的 v3.0 新架构。

---

## 1. 项目定位与架构全景：去掉了 Transformer 的什么，保留并升级了什么？

标准 Transformer 与分层稀疏 MoE 均受制于“固定层号栈 + 静态参数总量 + 离线全量重训”的刚性范式。**Adhara-SRG 不做分层套壳**，而是将序列建模算子与细粒度计算单元统一放入同一个球面路由空间 `routing_state`，按 Token、按步自主决定计算拓扑，并支持运行期非零扩容与单池双态持续更新。

| 维度 | 标准 Transformer / 分层 MoE | Adhara-SRG (v3.0) | 变更性质 |
| --- | --- | --- | --- |
| **执行拓扑** | 固定层叠 `Layer 0 .. L-1`（`layers.*` / `blocks.*` / `.mlp.`） | **无层叠动态图**：`SequenceOpPool` 与 `PagedUnitPool` 在 $S$ 步内按 `routing_state` 自主路由与回访 | **彻底去掉固定层栈** |
| **注意力缓存** | 逐层孤立 KV Cache，显存随层数线性增长，跨层不互通 | **每步共享 `SharedLatentKV` 潜态总线**（`d_kv_latent`），任意注意力算子完整观测前文且缓存不随算子数膨胀 | **去掉逐层孤立 KV** |
| **路由机制** | 逐层闭集静态路由 `Linear(d, E)`，被动单步分发 | **主动状态转移路由**：球面路由键 $k_i$ + 每单元独立转移矩阵 `E_i`（$E_i h_i$）+ 耦合 `Revisit Damping` + 锁门控 `Balance Bias` | **去掉闭集静态路由** |
| **容量扩展** | 静态固定参数矩阵，或新增全 0 专家从零冷启动训练 | **非零子空间分裂扩容（`SSE`）**：整份克隆已训练权重到新 `UnitPage` + `Paired Exclusion` 互斥抑制 + `Page INT8 Freeze` | **去掉固定矩阵与 0 初始化扩容** |
| **在线持续学习** | 无在线权重学习，或外挂独立快权重侧车导致合并偏移 | **单池双态**：同一 `PagedUnitPool` 内共存 `lock_factor` 锁定单元与 `writable_mask` 可写槽，配 `OfflineUpdater` + `RetentionGuard` | **去掉外挂侧车** |
| **归一化原语** | RMSNorm | **保留并升级**：FP32 安全 `RMSNorm`，全链路覆盖序列入口、单元入口、注意力头内 QK-Norm 与末级输出 | **保留并升级** |
| **位置编码** | 1D RoPE | **保留并升级**：原生 **3D `(t, y, x)` M-RoPE**（文本默认 `(t, 0, 0)`，预留多模态空间坐标）+ `<BOS>` 严格文档边界隔离 | **保留并升级** |
| **序列混合** | 全注意力或固定比例硬编码混合层 | **保留并升级**：`LatentAttnOp`（精确因果 Softmax 潜空间注意力）与 `DeltaRecurrentOp`（$O(L)$ 分块 WY Gated DeltaNet 线性递归）共存于 `SequenceOpPool` 自主选路 | **保留并升级** |
| **非线性映射** | 标准 SwiGLU FFN | **保留并升级**：球面归一化 SwiGLU $h_i = \operatorname{Norm}(\operatorname{SiLU}(G_i \tilde{x}) \odot U_i \tilde{x})$ 同步驱动残差输出 $V_i h_i$ 与图转移 $E_i h_i$，辅以占比小于 `1%` 的 `ResidualCore` 稳定器 | **保留并升级** |

### 架构数据流与持续演化全景

```mermaid
flowchart TD
    In["输入 Token 序列 → tok_emb & routing_init"] --> LoopStart

    subgraph GraphLoop["无层叠自主路由循环 (s = 0 .. n_steps_active - 1)"]
        LoopStart["隐藏态 x 与球面路由态 r"] --> SeqOps["SequenceOpPool: LatentAttnOp + DeltaRecurrentOp"]
        LoopStart --> KVBus["SharedLatentKV 潜态投影总线 (d_kv_latent)"]
        KVBus --> SeqOps
        LoopStart --> ResCore["ResidualCore (SwiGLU 稳定器, 占比小于 1%)"]
        SeqOps --> UnitNorm["unit_in_norm (x + dx_seq / sqrt(S))"]
        UnitNorm --> UnitPool["PagedUnitPool: 1/2 桶分组 BMM + Top-K 锁定单元 + top_k_writable 保底配额"]
        SeqOps --> DualUpdate["双轨更新: x 残差缩放累加 & r 球面动量转移 (E_i h_i + 耦合 Revisit Damping)"]
        UnitPool --> DualUpdate
        ResCore --> DualUpdate
        DualUpdate -->|"动态路由步进 (支持 randomized_steps 与 halt_head 早停)"| LoopStart
    end

    DualUpdate --> Head["final_norm → LM Head Logits (无对话历史输出)"]

    In -.->|"仅用户发言, 绝不回流模型回复"| WriteHead["OnlineSlotWriteHead (尾端乘法条件 + 背景吸收槽 m=0)"]
    WriteHead -.->|"原地单步 Delta 更新 (V_i, E_i, k_i)"| UnitPool

    UnitPool -.->|"高方差父单元非零克隆 + Paired Exclusion"| SSE["Subspace Split Expansion (SSE) & Page INT8 Freeze"]
    SSE -.->|"总参扩大, 激活参数严格 +0"| UnitPool

    UnitPool -.->|"定向多数席位 SSE + 0 梯度掩码 + promote_slots"| Updater["OfflineUpdater + RetentionGuard 原子回滚"]
    Updater -.->|"保留集退化超阈值则逐位逐页回滚"| UnitPool
```

---

## 2. 四大核心架构创新点

### 2.1 无层叠自主路由图（`SequenceOpPool` + `SharedLatentKV`）

- **算子池自治**（[adhara_core/sequence_ops.py](adhara_core/sequence_ops.py)）：精确因果潜空间注意力 `LatentAttnOp`（支持 QK-Norm、3D M-RoPE、`<BOS>` 跨文档零泄漏及稀疏查询快路径）与 $O(L)$ 分块 WY 线性递归 `DeltaRecurrentOp`（含短因果深度卷积与门控写入步长 $\tilde{\beta}_{t,c} = g_{t,c}\beta_{t,c}$）取消层号绑定，共同注册在 `SequenceOpPool` 中，由球面路由键 `op_keys`、`balance_bias` 与 `revisit_damping` 按 Token、按步竞争选路。
- **`SharedLatentKV` 全局共享总线**：每个路由步通过 `latent_down` 将隐藏态统一投影至紧凑潜空间 $Z^{(s)} \in \mathbb{R}^{B \times T \times d_{\text{kv}}}$。无论某 Token 在当前步动态选中哪一个 `LatentAttnOp`，都能完整观测位置 $1 \dots t$ 的全部前文；自回归解码每步仅缓存一份 $d_{\text{kv}}$ 潜向量，彻底解耦 KV 显存与算子数量。
- **动态路由深度与残差缩放**（[adhara_core/model.py](adhara_core/model.py)）：前向循环不绑定静态层数，支持训练期随机步数采样（`randomized_steps`）以及推理期按 `steps_override` 或 `halt_head`（`adaptive_halt`）弹性增减推理步数。每步残差增量按 $1/\sqrt{n_{\text{steps\_active}}}$ 缩放，`ResidualCore` 同步乘以 $\sqrt{n_{\text{steps}}/n_{\text{steps\_active}}}$，保持不同深度下激活方差一致。

### 2.2 主动图转移路由（`PagedUnitPool` + `Transition Projection E_i`）

- **每单元双输出**（[adhara_core/unit_pool.py](adhara_core/unit_pool.py)）：计算池由连续张量分页 `UnitPage` 组成，每个单元持有球面路由键 $k_i \in \mathbb{S}^{d_r-1}$ 与四个参数矩阵 $(U_i, G_i, V_i, E_i)$。单元激活特征 $h_{t,i} = \operatorname{Norm}(\operatorname{SiLU}(G_i \tilde{x}_t) \odot U_i \tilde{x}_t)$ 同时产生两路输出：
  - 内容残差增量：$V_i h_{t,i} \in \mathbb{R}^d$
  - **主动状态转移投影**：$E_i h_{t,i} \in \mathbb{R}^{d_r}$，与序列算子的 `transition_proj` 共同驱动下一步路由态演进：
    $$r_t^{(s+1)} = \operatorname{Norm}\!\Big(\alpha_r r_t^{(s)} + \Delta r_{t,\text{seq}}^{(s)} + \sum_{i \in \mathcal{A}_t^{(s)}} g_{t,i}^{(s)} E_i h_{t,i}^{(s)}\Big)$$
- **耦合阻尼（`Revisit Damping`）与锁门控 `Balance Bias`**：每次选中算子或单元后向 `damping` 轨迹注入归一化门控权重并按 `revisit_decay=0.50` 衰减，阻止单步原地空转的同时允许跨步多跳回访；负载均衡完全通过无辅助损失的符号更新调节 FP32 `balance_bias`，且受解锁因子 $(1 - \text{lock\_factor})$ 约束，不对已锁定单元施加漂移。
- **因果消融实证**：在 WikiText-103 留出集上将所有状态转移投影置零（`E_i -> 0`，即 `ablate_transitions=True`），静态 3 页模型 **`74.5%`** 的路由路径发生翻转变道，留出 PPL 从 `86.18` 恶化至 `91.68`（`+5.50`）；在线 SSE 扩容模型路由变化率高达 **`79.25%`**（PPL `90.44 -> 94.69`），证明图转移路由在真实主导计算路径。

### 2.3 恒定激活非零扩容（`SSE` + `Paired Exclusion` + `Page INT8 Freeze`）

- **子空间分裂扩容（`Subspace Split Expansion, SSE`）**（`PagedUnitPool.split_expand` / `grow_page`）：每个单元通过 1 步在线 Oja 更新持续追踪垂直于 $k_i$ 的输入主方差方向 `variance_axis`。扩容时按 `variance_ema` 与 `usage_ema` 选中高负载冲突父单元，**将已训练的非零权重 `(U, G, V, E)` 完整复制到新追加的 `UnitPage`**，沿正交主轴 $\pm \epsilon d_p$ 对分父子路由锥。新生单元在第 0 步即具备 100% 非零表达力，彻底消除冷启动断层。
- **向量化互斥抑制（`Paired Exclusion`）与局部 Sigmoid 门控**：新分裂孪生单元在 $\cos(k_a, k_b) > 0.85$（`pair_cos_threshold`）期间绑定互斥，共享耦合阻尼 $\max(u_a, u_b)$ 且仅较近一侧进入 Top-K 竞争；配合独立于总页数 $P$ 的局部 Sigmoid 归一化门控，确保扩容瞬间输出扰动接近于零，待孪生单元自然分化低于阈值后自动解绑。
- **分页 INT8 冻结（`Page INT8 Freeze`）**（`UnitPage.freeze_page_int8`）：成熟旧页支持按单元对称 INT8 量化并释放全精度参数与优化器状态（池存储缩减至 1/3 以下），且冻结页仍支持按需反量化提取权重以继续执行 SSE 分裂。
- **激活量严格守恒**：`verify_0.1b` 从 `3 页`（`102.58M`）扩至 `11 页`（`312.56M`，总参 3 倍）期间，每 Token 唯一激活参数严格保持 **`50.09M`（`+0` 增量）**。

### 2.4 单池双态持续学习（`Writable Slots` + `OfflineUpdater` + `RetentionGuard`）

- **单池双态统一架构**：不外挂独立快权重网络。高锁定基础单元（`lock_factor -> 1`）与在线可写槽位（`writable_mask=True`）共用同一个 `PagedUnitPool` 与路由空间。
- **仅用户发言的在线写入（`OnlineSlotWriteHead`）**（[adhara_core/model.py](adhara_core/model.py)）：对话推理时先以旧权重生成回复，再仅对本轮用户输入隐状态（严格隔离模型自生成输出）运行尾端乘法条件多槽写头 $q_m = u_m + d_m \odot \tanh(W_c h_{\text{end}})$。显式背景槽 `m=0` 负责吸收闲聊与假设（门控低于 `write_gate_threshold` 时可写槽逐位不动）；触发写入时对 Top-K 可写槽的 `(V_i, E_i, k_i)` 执行范数截断单步 Delta 更新。
- **受保护离线参数更新与原子回滚（`OfflineUpdater` + `RetentionGuard`）**（[adhara_core/updater.py](adhara_core/updater.py)）：离线调用 `OfflineUpdater.update()` 返回 `UpdateReport`，先对触达可写槽执行原地 `promote_slots` 晋升锁定并补充新可写槽，再对冲突锁定单元执行定向 SSE 分裂与节点级精确 `0.0` 梯度掩码局部更新（全部非目标单元权重零漂移）。更新结束前由 `RetentionGuard` 在保留集上校验退化幅度；若超出 `max_retention_degradation` 或出现非有限损失，立即按完整快照（含页数、冻结标记与全量参数）逐位原子回滚。
- **零历史冷启动持久化**：导出目录仅包含 `model.pt`、`config.json`、`tokenizer.json` 三个文件，严禁携带对话日志或外部知识库，由 `cold_subprocess_eval` 在独立全新子进程中零历史加载验证。

---

## 3. v3.0 关键工程与算法改进点（Commit `f827885` 硬核加固）

相比早期原型与前代实现，v3.0 在显存效率、内核吞吐、数值稳定性与持续纠错能力上完成了 7 项核心工程与算法重构：

1. **1/2 桶排序分组 BMM（Bucketed Token-Sorted Grouped-BMM）**（[adhara_core/unit_pool.py](adhara_core/unit_pool.py) `PagedUnitPool.forward_step`）
   按单页各单元被命中的最大 Token 频次动态划分为 1 桶（`max_cnt <= 48`）或 2 桶（`(1, 32)` 与 `(33, max_cnt)`），每页内每个活跃单元的 `(U, G, V, E)` 最多仅提取一次进入 `torch.bmm`，消除按 Token 展开拷贝权重导致的反向图 OOM，将单卡 12 GB 上 `verify_0.1b` 3 页（`102.58M`）BF16 训练峰值显存压至 **`4,202.5 MB`（`4.20 GB`）**。
2. **O(1) GPU 全向量化 `Paired Exclusion`**（[adhara_core/unit_pool.py](adhara_core/unit_pool.py) `PagedUnitPool.forward_step`）
   彻底替换早期 Python 逐对 `.item()` 主机同步循环，全部配对余弦检查、耦合阻尼 `torch.maximum`、落败侧 `-inf` 屏蔽与低余弦自动解绑均在 GPU 单次向量化张量操作内完成，消除 11 页规模下的 CPU-GPU 同步瓶颈。
3. **双态读取保底配额（Dual-State Guaranteed Read Quota，`top_k_writable=2`）**（[adhara_core/unit_pool.py](adhara_core/unit_pool.py)）
   在固定 `top_k_units` 激活预算内显式切分为锁定单元 Top-$K_l$ 与活跃可写槽 Top-$K_w$（`verify_0.1b` 中 `32 = 30 锁定 + 2 可写`），防止基础池扩容至数千单元后将在线可写槽状态彻底淹没。
4. **检查点安全的延迟 `balance_bias` 更新（`_pending_ckpt_stats`）**（[adhara_core/model.py](adhara_core/model.py)）
   开启 `grad_checkpoint(..., use_reentrant=False)` 分段梯度检查点时，禁止在重计算块内部原地修改 `balance_bias` 与 `variance_axis`，改为仅在初次前向收集路由统计至 `_pending_ckpt_stats`，于下次前向入口通过 `_flush_pending_ckpt_stats()` 安全刷写，根除梯度检查点反向重算时的路由分支不一致与形状报错。
5. **动量保持型 SSE 扩容同步（`sync_optimizer_after_expansion`）**（[adhara_core/trainer.py](adhara_core/trainer.py)）
   在 SSE 追加新 `UnitPage` 或旧页 `freeze_page_int8()` 后重建 AdamW 优化器时，完整保留所有存续可训练参数（词表嵌入、`SequenceOpPool` 及既有 `UnitPage`）的 AdamW 一二阶矩与步数状态（`exp_avg`、`exp_avg_sq`、`step`），仅新页参数从零初始化优化器状态，消除扩容重建优化器引发的全局动量清空与损失震荡。
6. **随机化路由深度训练（`randomized_steps` + 动态 $1/\sqrt{n_{\text{steps\_active}}}$ 缩放）**（[adhara_core/trainer.py](adhara_core/trainer.py), [adhara_core/model.py](adhara_core/model.py)）
   支持 `--randomized-steps` 在训练步间动态采样路由深度，前向同步按实际步数动态调整序列算子/单元池残差系数与 `ResidualCore` 深度比例，显著增强测试期外推多步推理的数值稳定性。
7. **多数席位自适应 SSE 离线更新 + 逐单元答案轨迹 `steer_direction` + 批量化 `_sequence_loss` + 早停阈值**（[adhara_core/updater.py](adhara_core/updater.py) `OfflineUpdater.update`）
   - **先晋升、再静音、后优化**：先将目标可写槽原地 `promote_slots` 进入锁定池，离线优化期间临时静音其余可写槽，确保锁定池独立接管新事实、清空可写槽后绝不回潮。
   - **多数席位自适应分裂**：`split_top_locked=None` 时自动分裂约 2/3 冲突锁定席位（`max(4, (top_k * 2 + 2) // 3)`）并叠加 `child_bias_boost=0.25`，使子单元在纠错路径上形成多数投票，父单元锁定继续保护邻近未修改知识。
   - **逐单元答案轨迹定向引导**：在答案生成 Token 跨度上按单元累计平均球面路由方向 `per_unit_steer[uid]` 作为 `steer_direction`，将子单元确定性定向至目标子空间（$+d_p$）。
   - **批量化 `_sequence_loss` 与早停**：多条样本一次性填充批算（Prompt 与 Pad 掩码 `-100`），达到 `target_correction_loss=0.05` 即提前终止，单次 5 轮连续纠错实验总耗时压缩至 `379.6s`。

---

## 4. 单卡 RTX 3080 Ti 12 GB 真实测量基准

以下全部数据均为 **单卡 NVIDIA RTX 3080 Ti 12 GB** 真实运行记录，严格区分实测数据与配置规划，无任何估算拼凑。

### 4.1 `verify_0.1b` 参数规模、峰值显存与吞吐扩展实测

测试条件：默认 `SRGConfig.from_preset("verify_0.1b")`（`d_model=512`, `d_routing=64`, `d_kv_latent=64`, `unit_rank=32`, `vocab_size=32768`, `n_steps=16`, `top_k_units=32`, `top_k_writable=2`, `6 LatentAttnOp + 2 DeltaRecurrentOp`, `512 units/page`, `26.25M/页`），`seq_len=512`，BF16，`grad_ckpt=True`。

| 模型 / 阶段 | 总参数量 | 每 Token 唯一激活参 | 批大小 / 冻结状态 | 训练吞吐 | 峰值显存 | 单 Token 解码延迟 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `Adhara-SRG (3 页初始)` | `102.58M` | `50.09M` | `bs=2`（全可训） | `326.2 tok/s` | `4,202.5 MB` | `252.5 ms/tok` |
| `Adhara-SRG (3 页初始)` | `102.58M` | `50.09M` | `bs=4`（全可训） | `583.4 tok/s` | `5,847.4 MB` | `245.5 ms/tok` |
| `Adhara-SRG (4 页, +1 页 SSE)` | `128.83M` | `50.09M`（`+0`） | 精确结构账本（`+26.25M/页`） | — | — | — |
| `Adhara-SRG (11 页扩容)` | `312.56M` | **`50.09M`（`+0`）** | `bs=2`（全可训） | `237.5 tok/s` | `9,436.7 MB` | `449.8 ms/tok` |
| `Adhara-SRG (11 页扩容)` | `312.56M` | **`50.09M`（`+0`）** | `bs=4`（8 页 INT8 冻结） | `474.2 tok/s` | `10,405.5 MB` | `485.4 ms/tok` |
| `Dense_52M` 基线（同 `seq_len=512`） | `52.11M` | `52.11M` | `bs=2` | `18,642.2 tok/s` | `1,919 MB` | — |
| `LayeredMoE_104M` 基线（同 `seq_len=512`） | `101.46M` | — | `bs=2` | `4,905.8 tok/s` | `3,518 MB` | — |

### 4.2 真实 WikiText-103 留出集四臂对比实测

测试条件：标准开源 WikiText-103（`1,228,800` 训练 tokens），四臂共用同一份从零训练的 `ByteBPE v2`（`V=4096`），同维度 `d=256`、8 步 / 8 层、同起点训练 600 步，统一在留出验证集上评测。

| 实验臂 | 总参数 | 每 Token 激活参 | 留出 Val PPL | 留出 Val CE | 训练吞吐 | 因果消融（`E_i -> 0`）与实时 SSE 观测 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Dense_Transformer` | `7.48M` | `7.48M` | `130.12` | `4.8685` | `48,948 tok/s` | — |
| `Layered_MoE` | `17.50M` | `~6.8M` | `133.64` | `4.8952` | `11,889 tok/s` | — |
| **`Adhara-SRG (3 页静态)`** | `17.66M` | **`5.10M`** | **`86.18`** | **`4.4565`** | `2,500 tok/s` | `E_i -> 0` 导致 **`74.5%`** 路由变道，Val PPL 恶化至 `91.68`（**`+5.50`**） |
| **`Adhara-SRG (2->4 页在线 SSE)`** | `12.6M -> 22.69M` | **`5.10M`（恒定）** | **`90.44`** | `4.5046` | `2,409 tok/s` | 第 200 步（`2->3` 页，256 分裂）即时 PPL 变动 **`-0.054`**；第 400 步（`3->4` 页，224 分裂）即时变动 **`+0.030`**；`E_i -> 0` 导致 **`79.25%`** 路由变道（`90.44 -> 94.69`） |

> **实测备注**：`2->4 页在线 SSE` 臂的最终 Val PPL（`90.44`）略高于 3 页静态臂（`86.18`），是因为该轮实验运行于 `sync_optimizer_after_expansion` 动量保持机制合入之前，两次 SSE 扩容重建优化器时重置了存量参数的 AdamW 动量。

### 4.3 严格 5 次连续纠错 Scope-2 持续学习实测（初版 `7a0df4d` vs v3.0 `f827885`）

测试协议：连续执行 5 轮独立事实规则纠错与 `OfflineUpdater.update()` 受保护离线更新；全部 5 轮完成后**清零所有在线可写槽**，导出纯权重并在**全新独立子进程中冷重启加载**（严格零对话历史），在 5 组未修改规则（15 题）与 5 组已修改规则（15 题）上评测直问、多跳推理与未见改写。

| 评测指标 | `7a0df4d`（初版单次少量 SSE） | `f827885`（v3.0 多数席位 SSE + 逐单元 `steer_direction`） | 变化说明 |
| --- | ---: | ---: | --- |
| 总参数 / 激活参数 | `2.64M -> 4.57M` / `1.80M`（恒定） | `2.64M -> 4.57M` / `1.80M`（恒定，`unchanged=True`） | 扩容期间激活参数严格 `+0` |
| 5 轮离线更新通过情况 | 5/5 接受 | **5/5 接受**（`ret_delta <= 0.0181`，总耗时 `379.6s`） | `RetentionGuard` 零退化突破 |
| **未修改 5 组规则（零遗忘）** | **`15/15`（100%）**：直问 5/5、多跳 5/5、改写 5/5 | **`15/15`（100%）**：直问 5/5、多跳 5/5、改写 5/5 | 保持 100% 零遗忘 |
| **已修改 5 组 — 直问** | `2/5`（40%） | **`5/5`（100%）** | `+60 pct` |
| **已修改 5 组 — 多跳推理** | `2/5`（40%） | **`5/5`（100%）** | `+60 pct` |
| **已修改 5 组 — 未见改写** | `0/5`（0%） | **`3/5`（60%）** | `+60 pct` |
| **旧错误回潮（Old-Error Resurfacing）** | `6/15`（40%） | **`0/15`（0%）** | 彻底清零旧错回潮 |

---

## 5. 当前局限与下一步工程路线

本仓库坚持直白披露当前短板，不夸大任何未实测指标：

1. **纯 PyTorch 吞吐劣势显著**：在 `d=256` 同 8 步/层条件下，当前纯 PyTorch 实现比同规模分层 MoE 慢约 **`4.8×`**（`2,500` vs `11,889 tok/s`）；在 `verify_0.1b`（16 步、`top_k_units=32`）下因循环内分桶排序、稀疏索引与多次小批量 kernel 启动开销，绝对速度仍偏低。
2. **尚未发布十亿 Token 级预训练流畅对话权重**：当前公开的是经过严格单元测试、消融审计与单卡验证的 v3.0 架构与训练/更新框架，尚无经百亿/十亿 Token 预训练的高流畅度通用对话权重。
3. **开放域未见改写泛化依赖大规模语义主干**：在冷启动 `2.64M -> 4.57M` 微型模型上，连续 5 次纠错的未见改写达到 `3/5`（60%）；但要对任意自然语言自由改写实现稳健泛化，必须先在足量语料上完成语言与语义主干预训练，再叠加双态持续学习。

### 下一步路线
- **融合算子提速**：使用 Triton / CUDA 编写融合 `PagedUnitPool` Token-Sorted Grouped-GEMM 与 `DeltaRecurrentOp` 分块内核，目标将吞吐差距压缩至分层 MoE 可比量级。
- **渐进 SSE 规模预训练复测**：基于 `verify_0.1b`（`102.58M -> 312.56M / A50.09M`）结合 `sync_optimizer_after_expansion` 与 `--randomized-steps` 在公开语料上完成中长程预训练，并复测扩容平滑度与深度外推曲线。
- **预训练主干上的开放域持续学习评测**：在具备基础语言能力的权重上执行多轮真实对话在线写入、受保护离线参数更新与跨进程冷重载审计。

---

## 6. 内置预设、零作弊审计规范、快速上手与仓库导航

### 内置配置预设（[adhara_core/config.py](adhara_core/config.py) 精确参数账本）

| 预设 | 当前状态 | `d_model` | 路由步数（`n_steps` / `max`） | 序列算子（`Attn + Delta`） | 分页（`init -> max` × `page_size`） | 精确参数规模（`parameter_report()`） |
| --- | --- | ---: | --- | --- | --- | --- |
| `tiny` | 已验证（CPU / CI） | `128` | `6` / `10` | `2 + 2` | `2 -> 6` × `32`（`12` 可写） | `0.83M -> 1.68M`（`0.72M` 激活唯一；`0.21M/页`） |
| `small` | 已验证（GPU 沙盒） | `256` | `10` / `16` | `3 + 3` | `3 -> 9` × `256`（`64` 可写） | `18.91M -> 49.06M`（`6.97M` 激活唯一；`5.03M/页`） |
| `verify_0.1b` | 已实测（RTX 3080 Ti 12 GB） | `512` | `16` / `24` | `6 + 2` | `3 -> 11` × `512`（`128` 可写） | **`102.58M -> 312.56M`**（`50.09M` 激活唯一；`26.25M/页`） |
| `scale_10b` | 集群规划目标（尚未训练） | `2560` | `24` / `36` | `6 + 10` | `10 -> 16` × `1024`（`512` 可写） | `11.01B -> 17.15B`（`2.31B` 激活唯一 / `3.16B` 激活计算；`1.02B/页`） |

### 零作弊硬性防火墙

- **零外部大模型与分词器库**：[tests/test_srg_core.py](tests/test_srg_core.py) 通过 Python AST 强制校验 `adhara_core/` 不得导入 `transformers`、`huggingface_hub`、`openai`、`anthropic`、`ollama`、`langchain`、`tiktoken`、`sentencepiece`、`tokenizers`、`jieba`、`sqlite3`。
- **零第一方正则表达式**：[tests/test_source_policy.py](tests/test_source_policy.py) 覆盖全仓库 Python、JS、HTML、Shell、YAML，禁止 `re`/`regex`、`grep`/`awk`/`sed` 及前端正则字面量。
- **零分层套壳键名**：[adhara_core/audit.py](adhara_core/audit.py) 中 `anatomy_report()` 强制校验 `state_dict` 包含 **`0`** 个 `layers.`、`blocks.`、`.mlp.`、`.moe.gate`、`transformer.h.` 键名，同时核验 `unit_pool.pages.`、`sequence_ops.` 与状态转移投影 `E` / `transition_proj.weight` 真实存在。
- **零历史冷重启核验**：`cold_subprocess_eval()` 在全新隔离 Python 进程中仅从 `model.pt` + `config.json` + `tokenizer.json` 加载权重并关闭写入与对话历史完成答题。

### 快速上手与反套壳验证命令

1. 安装开发依赖并运行全量测试（包含零正则、零外部库 AST 审查、SSE 零扰动、INT8 冻结、双态防回潮与独立子进程冷重载）：

```bash
pip install -r requirements-dev.txt
python -B -m pytest -q tests
```

2. 运行权重结构解剖、`E_i -> 0` 状态转移因果消融与动态路由拓扑导出（反套壳一键核查）：

```bash
python scripts/verify_audit.py --preset verify_0.1b
```

3. 运行三臂同算力基线对比（`Adhara-SRG` vs `BaselineDenseTransformer` vs `BaselineLayeredMoE`）：

```bash
python scripts/bench_three_arm.py --steps 40
```

4. 启动从零渐进 SSE 预训练（`verify_0.1b` `3 页 -> 11 页`，`102.58M -> 312.56M / A50.09M`）：

```bash
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```

或自定义启用随机路由深度与旧页 INT8 冻结：

```bash
python scripts/train_srg.py \
  --preset verify_0.1b \
  --corpus /path/to/corpus \
  --out-dir /path/to/out_dir \
  --steps 2000 \
  --batch-size 4 \
  --seq-len 512 \
  --expansion-steps "500,1000,1500" \
  --freeze-after 5 \
  --grad-ckpt \
  --randomized-steps
```

5. 使用零历史 CLI 查验已导出的便携纯权重检查点：

```bash
python -m adhara_core.serve --model-dir /path/to/out_dir --prompt "Hello" --no-write
```

### 核心模块与文档导航

| 文件 | 说明 |
| --- | --- |
| [README.md](README.md) | 英文主文档 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 架构总览、模块映射与实测摘要 |
| [docs/ADHARA_SRG_SPEC.md](docs/ADHARA_SRG_SPEC.md) | Adhara-SRG v3.0 完整数学公式与机制规格书 |
| [docs/ADHARA_HISTORY_ZH.md](docs/ADHARA_HISTORY_ZH.md) | Adhara 2 / 2.5 历史演进与实测边界留档 |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`、结构特殊 Token 与预设规模（`tiny` / `small` / `verify_0.1b` / `scale_10b`） |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `SequenceOpPool`、`LatentAttnOp`（3D M-RoPE + `SharedLatentKV`）、`DeltaRecurrentOp`（WY Gated DeltaNet） |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `PagedUnitPool`、`UnitPage`、1/2 桶分组 BMM、向量化 `Paired Exclusion`、`split_expand` / `grow_page`、`freeze_page_int8`、双态槽位操作 |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`、`ResidualCore`、`OnlineSlotWriteHead`、延迟检查点统计、零历史生成与便携权重 I/O |
| [adhara_core/updater.py](adhara_core/updater.py) | `OfflineUpdater`、`UpdateReport`、批量化 `_sequence_loss`、多数席位定向 SSE 与 `RetentionGuard` 原子回滚 |
| [adhara_core/trainer.py](adhara_core/trainer.py) | `train_with_expansion`、`sync_optimizer_after_expansion`、`train_episodic_correction_meta` |
| [adhara_core/audit.py](adhara_core/audit.py) | `anatomy_report`、`transition_ablation_report`、`topology_report`、`cold_subprocess_eval` |
| [adhara_core/baselines.py](adhara_core/baselines.py) | 同算力对照组 `BaselineDenseTransformer` 与 `BaselineLayeredMoE` |
| [adhara_core/serve.py](adhara_core/serve.py) | 零历史、零正则 CLI 与 FastAPI 推理运行时 |
