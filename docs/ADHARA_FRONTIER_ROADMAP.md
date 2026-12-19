# Adhara-Frontier 后续演进备忘录（Adhara2.5 → Adhara3 路线图）

> 本文档记录 `Adhara-Frontier` 终极六层理论蓝图中，**已落地部分**与**刻意延后至下一阶段的 3 项重型升级**。每次启动大版本迭代（`Adhara2.6` / `Adhara3`）前务必核对本文档的触发条件与验收门槛，避免过早工程膨胀或遗漏关键设计。

---

## 一、已在 `Adhara2.5` 完成落地的前沿核心原语（已实测通过）

| 能力 | 落点文件 | 核心实现 |
|---|---|---|
| **细粒度文档隔离学习式稀疏注意力 (`Learned NSA++ v2`)** | `neural/sparse_modules.py`、`neural/model.py` | 启用 `sparse_attn_learned_compress=True` 后每头独立学习块内显著性打分 `block_scorer`；`sparse_attn_sub_tile` 支持细粒度子块检索；采用严格因果 4-token 平滑锚点与可选 `sparse_attn_branch_gate=True` 动态融合门控；`comp_out` 与 Top-K 选块前均补齐严格 `<BOS>` 跨文档隔离掩码。 |
| **零同步排序分发 MoE + 无辅助损失均衡 (`Zero-Sync Sparse MoE`)** | `neural/sparse_modules.py`、`neural/config.py` | `_dispatch_moe_experts` 用单次 `argsort` + 单次 `bincount` 批量排序分发替代逐专家 `any()`/`nonzero()` 循环；支持 DeepSeek-V3 风格 `moe_aux_free_balance=True` 动态 `router_bias` 均衡。 |
| **统一语义空间 + 跨层对齐 + 可学习门控微专家路由 (`Cross-Layer SemanticHead + EMA + Learnable Gate`)** | `neural/model.py`、`neural/sparse_modules.py`、`neural/growth.py`、`neural/neurogenic.py` | 启用 `unified_semantic_routing=True` 后 `contrastive_loss` 同步对齐中层与终层 FFN 输入空间；新增 `embed_layer_centroids` 按层提取微专家质心并在 `event_driven_learn` 闭环复用；支持 `micro_expert_routing_decay < 1.0` 因果 EMA 与 opt-in `learnable_micro_expert_gate=True`（每专家可学习 `(gate_scale, gate_bias)`，经生长/合并/存档无损保留）。 |
| **有界滑窗全块潜空间递归推理核 (`O(L·W) LatentRecurrentCore` + 阻尼外推)** | `neural/sparse_modules.py`、`neural/model.py`、`neural/config.py` | 递归核内注意力切为有界滑窗分块 SDPA（`latent_recur_window` / `local_window_size`），彻底消除 `(B,1,L,L)` 稠密掩码与 KV 无限膨胀；支持 `grad_checkpoint`、`qk_norm=True` 与精确 `kv_cache_bytes_for_context` 记账；超出 `max_steps` 外推采用单调残差阻尼与 eval 不动点早停 `converged`。 |
| **连续潜空间思维链 (`ContinuousThoughtProjector`) + 原生过程价值头 (`ProcessValueHead`) + 服务层全量长窗闭环** | `neural/sparse_modules.py`、`neural/model.py`、`neural/serve.py` | `generate_autonomous`、`generate_with_thought` 与 `forward(..., continuous_thought_steps=...)` 全链路打通 Coconut 连续 `<MEM>` 思考（含 `max_think_tokens=0` 纯连续模式）；`serve.py` 解除硬编码 `6144` token 与 `48` 轮截断（按底座 `effective_inference_ctx_len * 0.72` 自动缩放，保留可选 `max_history_tokens` 覆盖）。 |
| **防作弊多轮梦境 RLVR / GRPO 引擎 (`DreamingGRPOTrainer` + FSDP + TD(λ) + KV 分叉树搜索)** | `neural/rlvr.py`、`neural/trainer.py` | 支持 `train_grpo_stage(use_fsdp=...)` 与默认冻结分片 `ref_model`（零 CPU↔GPU 全量权重互换，可选 `ref_cpu_swap=True` 回退）；`ProcessValueHead` 升级为步级 `TD(λ)` 目标（多轮工具环境叠加轮末中间奖励）；`reason_with_search` 支持多检查点 PRM 剪枝与 KV-Cache 分叉束搜索；`_find_mem_anchors` 全语料均匀跨步采样（上限提升至 `8M`）。 |
| **版本化分词器 (`ByteBPETokenizer v2`) + 大规模稳定件与续训** | `neural/tokenizer.py`、`neural/trainer.py`、`neural/config.py` | 新增 `regex_version="v2"`（单数字 `[0-9]`、词首附着空格、无 12 字硬截断 CJK）且旧 `tokenizer.json` 默认 `v1` 兼容；补齐 `qk_norm=True`、`z_loss_weight`、7B `tie_embeddings=False`、FSDP `buffer_dtype=torch.float32`、旁路 `trainer_state.pt` 无损续训；修复 `Context-Dropout` 跨 `<BOS>` 串味、`InfoNCE` 零重叠同文档双视图+跨卡 `all_gather`、`Coconut` `<BOS>` 隔离采样。 |
| **随机草图正交零空间 (`Sketch-ONSP`)** | `neural/neurogenic.py` | 对 `d_in > 256` 的宽层自动切换为单遍流式 Nyström 低秩草图 SVD（$O(N \cdot d \cdot r + d \cdot r^2)$），无需分配 $(d, d)$ 稠密协方差矩阵，直接兼容 0.5B → 百亿级规模。 |
| **跨代不变规范神经总线 (`GICSB v2` + 便携快权重 + 跨词表对齐)** | `neural/soul_bus.py`、`neural/model.py`、`neural/growth.py` | 纯实数张量 `.soulbus.pt` (`adhara_soul_cartridge_v2`) 跨代零文本热插拔，支持 `soul_bus_memory=True` 联合迁移 `bus_live_S` 与 PCIe 扩宽补零；`align_soul_bus_cross_gen` 支持跨词表公共前 `V_common` 维 Write-ABI 对齐。 |

---

## 二、待后续实现的 3 项重型升级（提醒清单）

### 待办 1：非线性二阶快速联想记忆（Nonlinear Kronecker-Delta Memory）

- **目标**：把 `neural/linear_delta.py` 中当前的一阶线性外积状态 $S_t \in \mathbb{R}^{D_k \times D_v}$ 升级为带非线性隐层与显式擦写的二阶快速联想网络，配合 **多跳 Context-Dropout（Multi-Hop Context-Dropout）** 预训练，使模型在完全踢掉上下文后不仅能直接回忆 $A \to B$，还能在快权重内部完成隐式多跳组合推理（由 $A \to B$ 与 $B \to C$ 直接推出 $A \to C$）。
- **为什么当前 `Adhara2.5` 暂不做**：
  - 当前纯 PyTorch 分块 WY 并行依赖于一阶线性状态方程 $(I + L) U = \beta(V - g K S_{\text{prev}})$，才能做到单张 RTX 3060 流畅跑 128K（2.27 GiB 显存）且原生兼容昇腾 NPU Cube 核；
  - 若在纯 PyTorch 里直接加入逐 token 非线性内循环，吞吐会倒退 3×–5×（重演 Adhara2 Titans MLP 的性能陷阱）。
- **触发条件（何时开工）**：
  1. 拥有专用定制算子支持（CUDA **Triton / CUTLASS** 分块融合核，或华为昇腾 **Ascend C** 定制算子）；
  2. `Adhara2.5` 线性 Gated DeltaNet 在真实长文语料上已验证完成 32K–128K 大海捞针与单跳无上下文回忆基线。
- **代码接口预留**：`AdharaBlock` 已将线性状态层抽象为 `self.memory` 统一契约（`forward`、`episode_step`、`memorize_online`、`sync_live_from_init`、`relax_live_memory`），未来可直接新增 `neural/nonlinear_delta.py` 无缝替换，无需改 `trainer.py`、`sleep_guard.py` 或 `tenant_memory.py`。
- **验收门（Go/No-Go）**：
  - 在 128K 长度下相对纯线性 Gated DeltaNet 延迟增幅 `< 35%`；
  - 无上下文两跳推理测试（$A \to B, B \to C \Rightarrow A \to C$）准确率比一阶线性 DeltaNet 提升 `≥ +25%`。

---

### 待办 2：原生全模态早融合 + JEPA 潜世界因果预测双目标（Adhara3 核心）

- **目标**：
  1. **第 0 层早融合（Early-Fusion）**：文本 `ByteBPE`、动态分辨率图像/视频时空 Patch（固定分桶兼容昇腾 NPU）、离线离散音频 Codec Token（12.5 Hz）、以及 HoiLai 已有积累的 **WSV 物理世界状态张量（$O_t, r_t, P, G$）** 统一进入同一条 4D 时空 M-RoPE 主干流；
  2. **生成 × JEPA 双目标联合训练**：
     $$\mathcal{L} = \mathcal{L}_{\text{Gen}}(\text{语言/代码/动作}) + \lambda\,\mathcal{L}_{\text{JEPA}}\!\left(\hat{z}_{t+\Delta}(h_t, a_t),\ \operatorname{sg}(z_{t+\Delta})\right)$$
     在抽象因果潜空间预测干预动作 $a_t$ 后的未来世界状态（通过 EMA 目标编码器防止表征塌缩），打通语言大脑与物理直觉。
- **为什么当前 `Adhara2.5` 暂不做**：
  - 当前 `Adhara2.5` 聚焦纯文本/代码长程底座；在没有图文视频音频 + WSV 轨迹多模态数据集支撑前，强加 JEPA 视觉/动作头只会成为无信号噪声分支。
- **触发条件（何时开工）**：
  1. `Adhara2.5`（0.5B / 1.5B-MoE）纯文本线性长程底座收敛达标；
  2. 备齐至少 **1–1.5 TB 精选四模态入门包**（文本 + WebDataset 图文 + H.264 短视频 + 离散 Codec 音频 + WSV 仿真轨迹）用于 `Adhara3-0.5B` 破壁原型。
- **代码接口预留**：
  - `neural/sparse_modules.py` 的 `SemanticHead` 已验证对比/潜表征辅助头在 `trainer.py` 中的联合优化模式；
  - `neural/linear_delta.py` 的 $O(L)$ 线性主干已天然适配视频/音频动辄 10 万+ token 的超长序列；
  - `neural/config.py` 的 `arch_version` 字段已预留 `"adhara3"` 分支路由，保证历史 `soul.pt` 兼容。
- **验收门（Go/No-Go）**：
  - 跑通实机 60 秒闭环 Demo：“摄像头看一眼新物件 + 语音命名 → 清空上下文并重启 → 再次扫过桌面直接认出物件、判断物理支撑状态并用语音回答，且旧能力 0% 遗忘”。

---

### 待办 3：闭环梦境自我博弈引擎大规模扩展（核心已落地 `neural/rlvr.py`，后续扩展课程提案器与容器沙盒）

- **当前进展**：核心算法引擎（`DreamingGRPOTrainer`、`ExactMathVerifier`、`SymbolicRuleVerifier`、`PythonUnitTestVerifier`、`reason_with_search` PRM 回溯、连续 `<MEM>` 思维端到端 RLVR 梯度 + Sketch-ONSP 保护）已在 `neural/rlvr.py` 实现并验证通过（纯 0/1 客观验证器自我博弈从 `25% → 100%`）。
- **后续规模化待办（0.5B+ 基座就绪后开启）**：
  1. **醒时事件捕获**：由 `EventDrivenPlasticity` 记录高惊讶度失败任务、工具/代码执行报错、以及高 `epistemic_uncertainty` 未解难题；
  2. **睡眠期自主出题 + 客观验证器自我博弈**：由内部课程提案器围绕薄弱点生成反事实变体题，接入客观沙盒验证器（Python/C++ 编译器与单测、Lean 4 形式化数学证明器、MuJoCo/LIBERO 物理仿真器），在睡眠期执行 **潜空间递归/树搜索 + 过程级 GRPO / RLVR**；
  3. **策略蒸馏与零遗忘固化**：将搜索发现的新解题策略通过 **Sketch-ONSP 正交零空间投影 + 增量原子回滚** 写入新长出的神经发生微专家节点，把“多步慢搜索”固化成“一步快直觉”。
- **为什么当前 `Adhara2.5` 暂不做**：
  - RLVR 自我博弈属于独立于模型前向架构的后训练系统工程，且要求基座模型自身已具备基础代码/数学生成能力（至少 `0.5B–4B` 规模），才能在沙盒中采样到非零正奖励轨迹；在 120M 早期沙盒上运行 RLVR 只会得到全 0 奖励。
- **触发条件（何时开工）**：
  1. 训出至少 `Adhara2.5-0.5B` 或 `1.5B-A0.45B MoE` 基座，在基础 Python 编程 / 数学应用题上 `pass@8 > 25%`；
  2. 搭建好隔离沙盒执行器（Docker / Bubblewrap 无网只读容器，防止生成代码破坏宿主机）。
- **代码接口预留**：
  - `neural/neurogenic.py`：`EventDrivenPlasticity`（捕获高惊讶度失败）、`OrthogonalNullSpaceProjector`（Sketch-ONSP 事前零伤害投影）、`consolidate_micro_expert_graph`（融合与剪枝）；
  - `neural/sleep_guard.py`：`guarded_sleep(..., train_experts_only=True, orthogonal_nullspace=True, consolidate_graph=True)`（2.8 MB 增量快照 + 分层动态探针原子提交）；
  - `neural/model.py`：`epistemic_uncertainty` 与 `<MEM>` 自主思考接口。
- **验收门（Go/No-Go）**：
  - 连续 20 轮睡眠自我博弈后，在完全未见的 held-out 代码/数学验证集上 `pass@1` 显著提升（`≥ +8%`），同时旧域分层锚点探针遗忘率严格维持 `0.0%`。

---

## 三、配套预训练同构说明（MoE × 微专家统一路由）

- `Adhara2.5` 已在 `neural/model.py` 与 `neural/sparse_modules.py` 中落地 `unified_semantic_routing=True`（已在 `adhara25_1b` / `adhara25_3b_moe` / `adhara25_7b_moe` 默认启用，旧 checkpoint 默认关闭保 100% 兼容），将 `SwiGLUMicroExpert` 严格因果前缀路由统一迁入 `SemanticHead` 各向同性语义嵌入空间；
- 后续启动超大规模（`>7B`）3D 并行预训练时，可进一步将预训练 `SparseMoESwiGLU` 路由器与后天微专家共享同一语义路由器底座，并配齐 TP/PP/EP/CP 跨节点并行通信原语与容器级无网代码沙盒集群。

---

## 四、跨代无文本纯权重迁移标准：GICSB v2（Generation-Invariant Canonical Soul Bus）

> **核心原则**：跨代升级（如 `Adhara2.5 → Adhara3 → Adhara4`）时，**零原始对话文本落盘、零历史重放、零外部 RAG**——迁过去的必须是 100% 纯连续实数神经权重张量（`.soulbus.pt` 灵魂内存条）。

### 已落地基础原型（`neural/soul_bus.py` + `config.soul_bus_dim`）
1. **双边读/写 ABI 严格对齐（修复单边 `P_in` 漏洞）**：
   - **读口对齐（Read-ABI）**：$\mathcal{L}_{\text{read}} = \sum_s \| z_s^{(B)}(x) - \operatorname{sg}(z_s^{(A)}(x)) \|_2^2$；
   - **写口雅可比对齐（Write-ABI）**：在公共无监督校准文本上向总线注入各向同性高斯微扰 $\delta z_s$，最小化两代输出 Logit 偏移差异 $\text{MSE}(\Delta \ell^{(B)}, \operatorname{sg}(\Delta \ell^{(A)})) + \text{KL}$，仅训练新代薄接口 $(P_{\text{in}}^{(B)}, P_{\text{out}}^{(B)})$、**完全冻结新代主干**（0% 拖低新代智商天花板）。
2. **相对深度锚点槽位（免疫层数变化）**：
   - 总线插槽绑定至上半层固定相对深度锚点（`soul_bus_slots`），无论 `4L → 6L` 还是 `24L → 48L`，槽位编号永久一一对应。
3. **PCIe 风格追加扩容（取代脆弱超网络）**：
   - 未来总线扩容（如 `D_bus: 256 → 512 → 1024`）时，旧维度永久锁死在前 `[0:D_old]` 通道，旧代灵魂卡插入新代宽总线时高位自动补零，天然向下兼容。
4. **总线 `bus_live_S` 快权重联合热插拔（`adhara_soul_cartridge_v2` 已落地）**：
   - 启用 `soul_bus_memory=True` 后，每个 `CanonicalSoulBusSlot` 挂载固定 `head_dim=16` 的 Delta-Rule 快权重状态 `bus_live_S`（形状 `(bus_dim // 16, 16, 16)`）；`memorize_bus_online()` 支持零文本事实覆盖更新，`.soulbus.pt` (`v2`) 同时导出与挂载微专家和 `bus_live_S`，PCIe 扩宽时新通道自动零填充并向下兼容 `v1` 灵魂卡。

### 后续大代际演进待办（`Adhara3 → Adhara4` 触发）
1. **公共流形安全微调校准（Public-Manifold Safe Calibration + Sketch-ONSP）**：在百亿级跨代热插拔后，可选在极少量官方公共校准文本（绝不碰用户私密记录）的质心邻域上，对新代总线接口做 5–10 步 Sketch-ONSP 微磨合，将跨代非线性误差从 ~3% 进一步压向 `0.0%`；
2. **社区可移植技能卡商店（Portable Soul Cartridge Hub）**：以 `.soulbus.pt` 作为社区统一插件格式，确保开发者在 `0.5B` 上训出的技能微专家与快权重可直接热插拔进未来 `4B / 8B / 70B` 底座。

