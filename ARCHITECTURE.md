# Adhara2 架构设计与验收约定

本文档记录 **Adhara2（弧矢七）显存动态快权重与自生长微专家神经大脑（`neural/`）** 的核心架构设计与验收契约。

- 详细规格与独立验收报告索引：
  - **持续学习（证据账本、限预算实验、保护性睡眠与生命周期诊断）**：[spec/continual_learning.md](spec/continual_learning.md)
  - **无原文神经记忆回忆训练与对照验收**：[spec/memory_recall.md](spec/memory_recall.md)
- 启动、语料、训练与接口速查见 [README.md](README.md)（[English README](README_EN.md)）；开源权重规格见 [MODEL_CARD.md](MODEL_CARD.md)；协议为 [Apache-2.0](LICENSE)。

---

## 一、总体边界与不可妥协的工程防火墙

1. **零先天预训练基座与零第三方大模型框架**：
   - `neural/` 仅基于原生 PyTorch 编写全部注意力、RoPE、Titans 快权重、字节级 BPE 与 SimPO 对齐，AST 审计（[tests/test_neural_brain.py](tests/test_neural_brain.py)）强制禁止导入 `transformers`、`huggingface_hub`、`peft`、`trl`、`vllm`、`tiktoken`、`sentencepiece`、`jieba`、`openai`、`anthropic`、`ollama`、`sqlite3`，并禁止在核心神经模块中硬编码中文回复话术。
2. **开源基座与个性化分叉设计**：
   - **开源通用活体基座（`Adhara2-363M-Preview → Adhara2-1B → Adhara2-8B`）**：不靠系统提示词演戏，具备自然流畅语言逻辑、温和有人情味、诚实“不懂就问”与可生长记忆机制，采用 Apache-2.0 向社区完全开源。
   - **冻结主干的私有个性化微专家**：用户或开发者可在开源基座上冻结慢权重主干，通过 `SwiGLUMicroExpert` 与保护性 SimPO 睡眠将个人偏好、人设或领域知识沉淀进独立增量参数中，零灾难性遗忘。

---

## 二、核心神经大脑架构（`neural/`）

### 1. 字节级无 `<UNK>` 分词与结构词元（`neural/tokenizer.py`）

- 从零训练 UTF-8 字节级 `ByteBPETokenizer`（主力词表 `32,768`），前 8 位保留为固定结构词元：`0:<PAD>`、`1:<BOS>`、`2:<EOS>`、`3:<USER>`、`4:<AI>`、`5:<SYS>`、`6:<MEM>`、`7:<SEP>`；字节 `0..255` 映射至 `[8, 263]`，确保无标点、错别字、中英多语与生僻符号 100% 无损编解码。
- **单一模型自主思考路由（`AdharaNeuralBrain.generate_autonomous`）**：推理输入止于 `<USER> ...` 之后，由神经网络直接比较下一词元 `logit[<MEM>]` 与 `logit[<AI>]` 自主决定“先进入 `<MEM>` 内部思考再开口”还是“直接 `<AI>` 快答”，不拆分双模型。

### 2. 混合注意力骨干与 1M–2M 终身可扩展底座（`neural/config.py`, `neural/model.py`）

每个 `AdharaBlock` 串联三个子层：**GQA 混合因果注意力 + Titans 神经长期记忆层 + SwiGLU FFN**，并由 **16D 无标签连续潜态**经 `AffectEncoder` + AdaLN 调制。

- **GQA + 3:1 局部 4K 滑窗 / 全局 YaRN 混合注意力**：
  - `mid` / `pro` / `1b` / `xl` 启用 `local_window_size=4096`、`global_attn_every=4` 与 `rope_theta=500000.0`（主力 `1b` 为 24 层 = 18 局部 4K + 6 全局 YaRN，7:1 GQA：`14` Q 头 / `2` KV 头）。
  - 局部层 KV 缓存按滑动窗口 $O(1)$ 截断，将 `1b` 在 `1M` 上下文下的 BF16 KV 显存压至 **`6.07 GB`**（`2M` 仅 **`12.07 GB`**），配合 Dynamic NTK 分桶外推实现训练 `4K` → 推理 `8K` 平滑外推，且采用惰性 RoPE 缓存保证长上下文冷启动零额外内存开销。
- **跨文档 `<BOS>` 严格隔离（Attention + Titans 快权重双隔离）**：
  - 训练打包流按 `doc_ids = (input_ids == BOS_ID).cumsum(dim=-1)` 构造文档隔离掩码；跨文档注意力严格为 0，在 [neural/memory_layer.py](neural/memory_layer.py) 中跨文档的 Titans 快权重读取经 `carry_mask` 复位至 `priors (W1_init, W2_init)`，且只有每个记忆块末尾文档的内容能通过 `write_mask` 传递至下一块状态，彻底消除文档串味。
- **16D 无标签连续潜态（`AffectEncoder` + `evolve_latent_state`）**：
  - 废除人工命名的离散情绪标签与手工规则公式，使用 16 维零中心连续隐向量，由门控神经状态演化头结合隐层语义与真实 `memory_surprise` 自主平滑更新（同时向下兼容 4D 稳态向量）。

### 3. Titans 动态快权重记忆与无原文反事实训练（`neural/memory_layer.py`, `neural/recall.py`）

- **显存常驻快权重与锚定弹性遗忘**：
  - 每层维护慢先验 `(W1_init, W2_init)` 与常驻显存/HBM 的活体快权重 `(live_W1, live_W2)` 及惊奇动量 `(live_S1, live_S2)`。
  - 在线写入 `memorize_online` 按 `memory_chunk_size` 分窗顺序流式写入（16K–128K+ 零截断），计算关联预测误差 $\delta_t = \text{SiLU}(k_t W_1) W_2 - v_t$ 的解析梯度，由自学习门控 $(\alpha_t, \eta_t, \theta_t)$ 控制遗忘、写入与动量，并**锚定 `W_init` 做弹性衰减与信任域裁剪**（`max_drift_from_init`），防止多轮在线更新引发权重塌陷。
- **反事实无原文回忆训练（`episode_step` + `_forward_recall` + `trainer.py`）**：
  - 在 Stage 2 中以 `--recall-every 8 --recall-weight 0.1` 周期性注入成对反事实练习（[config/recall_episodes.json](config/recall_episodes.json) 覆盖 `direct`、`distractor`、`correction` 三类）：对同一提问分别写入互斥事实，写入过程与在线推理共享 `_online_write_gates` 与 3 步 `_write_bank_tensor` 规则并保留计算图可求导；提问阶段不提供原文、历史锚点或 KV 缓存，使用 `-answer + softplus(foil - answer)` 联合优化正确似然与正反分差。
  - 独立验收工具 [neural/eval_recall.py](neural/eval_recall.py) 在留出题池上固定种子运行 4 条件对照（`baseline` / `history_only` / `memory_only` / `both`），以 `paired_flip_rate` 为核心指标。

### 4. 终身无重训生长接口（`neural/model.py`）

模型原生内置 5 类无损扩容与修剪能力：
1. **在线动态神经发生与突触修剪**：`grow_memory_banks()` / `prune_memory_banks()`。核心记忆脑区漂移逼近饱和且持续高惊奇时，各层自动分配新 Titans 记忆槽（近零初始化，出生瞬间零遗忘）并记录语义中心向量，推理采用「核心脑区 + Top-K 稀疏路由」；睡眠期回收长期闲置或信号微弱的噪点脑区。
2. **零遗忘深度生长**：`grow_backbone_layers(num_new_layers)` 插入新 `AdharaBlock`，残差输出投影零初始化，插入瞬间与旧模型前向输出误差 `< 1e-5`。
3. **保函数 FFN 宽度生长**：`widen_ffn(new_ffn_hidden)` 按 Net2WiderNet 保函数等价拓宽 SwiGLU 隐藏维，误差 `< 1e-5` 并写入 `ffn_hidden_override` 支持 `strict=True` 重载。
4. **渐进长上下文扩展**：`extend_context(target_len)` 一键推进 `4K → 16K → 128K → 512K → 1M → 2M` 并同步重标 `rope_theta`。
5. **路由式增量微专家自生长**：`grow_micro_experts(rank, label, centroid, layers, freeze_existing=True)` 在指定层（默认上半层）的 `SwiGLU` 旁挂载低秩门控 `SwiGLUMicroExpert`；输出投影 `up.weight` 零初始化保证出生瞬间与原模型逐比特等价，默认冻结既有微专家防遗忘，并经 `micro_experts_spec` 持久化，100% 兼容不含该字段存档的 `strict=True` 加载。

---

## 三、类人三层记忆体系与 128K 连续短时记忆流

1. **瞬时工作记忆与 128K 连续短时流（`neural/serve.py`）**：
   - 最近至多 **48 轮 / 6,144 tokens** 进入 `4K–8K` 逐字精确 Attention 窗口；
   - 超出精确窗口的较早轮次保留在每用户 `128K`（`SHORT_TERM_STREAM_TOKEN_BUDGET = 131,072`）短期流中，自动抽取最多 4 条置顶或高惊奇锚点回填，并全部流式刻入 Titans 显存快权重；
   - 跨轮自动注入轻量相对时间间隔标签（如 `[+15m]` / `[+3h]` / `[+2d]` / `[+1w]`），赋予时间跨度感知。
2. **三层生物时间窗口淘汰（`neural/sleep_replay.py`）**：
   - `SurpriseReplayBuffer`（默认容量 `4,096`，时间窗 `short_term_window_hours = 72.0`）按优先级管理记忆：`short_term`（72 小时全量保护）→ `long_term_important`（置顶、重复提及 `mentions >= 2`、高正反馈或高显著性自动晋升）→ `long_term_unimportant`（过窗低重要度优先淘汰）。
3. **原生记忆转译器（`neural/memory_compiler.py` + `config/memory_compiler_templates.json`）**：
   - 零外部 LLM，将用户大白话编译为多视角 `<USER>/<MEM>/<AI>` 对话轨迹，支持预览后高强度写入快权重并置顶入回放池。

---

## 四、持续学习闭环、保护性睡眠与纯神经诊断

详尽运行契约见 [spec/continual_learning.md](spec/continual_learning.md)，核心由四个模块组成：

1. **每用户证据与知识缺口账本（`neural/evidence.py`, `neural/learning.py`）**：
   - 持久化至 `<soul_dir>/users/<user_storage_key>.evidence.json`（原子 `fsync + os.replace`，单用户上限 512 条证据 / 128 个缺口 / 10 MiB）。
   - 封闭来源集合：可信源 `{verified_lab, human_correction, positive_feedback}` 可形成 `known`；普通声明 `testimony` 仅记为 `unverified`；多值冲突标记为 `conflict`；最新 `human_correction` 覆盖历史并保留完整 `provenance` 与 `as_of` 时间点快照查询。
   - 对话接口支持 `evidence_mode = auto | strict | off`，返回 `reply_origin = model | evidence | abstain`；训练监控预览实例强制 `learning_enabled=False` 禁止写入和覆盖存档。
2. **限预算可验证自主实验台（`neural/learning_lab.py`, `neural/_lab_runtime.py`）**：
   - 内置轻量无外挂符号探究沙盒（`switch` 开关与 `pattern` 规律黑盒），每用户独占 `learning_lab/<user_key>.json` + 跨平台文件锁（Windows `msvcrt` / Linux `fcntl`）。
   - 每步行动前先持久化扣减预算防崩溃白嫖；归纳出规则后必须在**独立验证场景**用未见输入或规划动作复验通过，才以带 `[task_id]` 作用域的 `verified_lab` 证据发布并写入快权重与可信回放池。
3. **保护性睡眠巩固与原子回滚（`neural/sleep_guard.py`, `neural/sleep_replay.py`）**：
   - 睡眠前通过 `LearningLoop.reconcile_replay()` 清理过时目标，并在会话锁内执行 `_SleepSnapshot` 全量 CPU 快照（含权重、buffers、`grown_banks`、`requires_grad` 与微专家冻结标志）。
   - **仅允许可信来源的新回放**更新共享慢权重，混入 `sleep_anchors.jsonl` 与 L2 锚定防漂移，剪枝后再在固定探针（`config/sleep_probes.jsonl`）与至多 8 条近期已巩固记录上同时评测 `slow` 和 `live` 双路径：
     - 任一旧题损失升高 `> 0.05 nats`、新样本平均损失未改善或出现非有限值 → **全量原子回滚模型、记忆脑区与回放状态**。
4. **全生命周期纯神经对照诊断（`neural/eval_lifetime.py`）**：
   - 剥离服务、历史原文与证据账本，对任意只读 `soul.pt` 依次测 `baseline → after_write → after_interference → after_correction → after_sleep → after_reload` 六阶段与 `retained / corrected / unwritten` 三队列，输出可复现 JSON 诊断报告。

---

## 五、自生长微专家、零外挂语义账本与个性化 SimPO 睡眠

由 [tests/test_self_growth.py](tests/test_self_growth.py) 端到端验收：

1. **路由式增量微专家与仅专家睡眠微调（`neural/model.py`, `neural/sleep_replay.py`）**：
   - `SwiGLUMicroExpert` 挂接于 `SwiGLU.micro_experts`（默认空，无额外权重键）；当存在微专家时按序列均值特征与各微专家单位 `centroid` 做 Top-2 稀疏余弦加权路由；
   - `encode_text_embedding(tokenizer, text)` 纯用 Adhara2 自身最终隐层均值池化生成单位句向量（零外部嵌入模型），供机主调用 `POST /api/learning/grow_expert` 基于 `seed_text` / `label` 自算中心向量原地长出新微专家；
   - 配合 `set_backbone_trainable(False)` 与 `guarded_sleep(..., train_experts_only=True)`，可在**完全冻结慢权重主干与旧专家**的情况下仅微调新活跃微专家。
2. **零外挂语义化证据账本（`neural/evidence.py`, `neural/learning.py`）**：
   - 保留 `EvidenceLedger.lookup()` 严格字面匹配与落盘 schema 不变；新增 `canonicalize_question()` 与 `lookup_semantic(question, embed_fn=..., min_score=0.78, ambiguity_margin=0.04, as_of=...)`；
   - `evidence_mode="auto"` 下精确未命中时，结合标点折叠、字元 2/3-gram、包含度与自身缓存句向量余弦相似度混合召回；不同答案候选项分差小于 `ambiguity_margin` 时返回 `unknown`（`match_type="ambiguous"`）拒绝乱猜；`strict` 模式仍坚持严格字面精确匹配。
3. **隐式负反馈捕捉与受保护个性化 SimPO 睡眠（`config/implicit_feedback_rules.json`, `neural/sleep_replay.py`, `neural/sleep_guard.py`, `neural/serve.py`）**：
   - `detect_implicit_dissatisfaction()` 加载外置双语规则识别 `too_verbose` / `lecturing` / `ooc` / `off_target` 四类隐式不满并写入回复元数据 `learning.implicit_feedback`；
   - `SurpriseReplayBuffer` 维护 `preference_pairs` 队列（上限 512，随 `replay_buffer.json` 持久化）；用户在 `POST /api/feedback` 提交 `corrected_target`、软拒绝后点赞新回复或调用 `POST /api/learning/prefer` 时自动沉淀可信 `(chosen, rejected)` 偏好对；
   - `SleepConsolidator.consolidate()` 支持混合或独立执行无参考 SimPO 偏好微调；`guarded_sleep()` 在纯偏好睡眠下要求 64 条探针双路径退化 `<= 0.05 nats` 且 `preference_margin` 严格上升才提交，否则整包原子回滚。

---

## 六、公网多租户安全与跨硬件执行

1. **一人一脑隔离与防投毒门禁（`neural/tenant_memory.py`）**：
   - `PerUserMemoryPool`：公共慢权重 `W_slow` 与先验 `(W1_init, W2_init)` 在线绝对只读；每位用户独享隔离槽位，经 **VRAM 活跃槽 ↔ RAM LRU ↔ 磁盘 `users/<hash>.pt`** 三级调度，支持 `DELETE /api/users/{user_id}/memory` 一键擦除。
   - `WriteAdmissionGate`：回复与写入彻底解耦，基于 [config/write_guard_rules.json](config/write_guard_rules.json) 拦截提示词注入、危险投毒、刷屏乱码、极端惊奇度尖峰与退化循环；动态维护 `trust_score`，恶意账号信任跌破 `0.25` 自动沙盒隔离。
2. **统一跨硬件后端（`neural/device_utils.py`, `neural/trainer.py`, `neural/preference.py`）**：
   - **NVIDIA CUDA**：原生 BF16 + Flash SDPA + `torch.compile` + Fused AdamW + `torchrun` NCCL DDP；检测到 Pascal `sm_61`（如 Tesla P40 24G）自动切 FP32。
   - **华为昇腾 NPU（CANN 8.0 / PyTorch 2.1）**：自动加载 `torch_npu`、禁用不兼容的动态编译、启用 `npu_rms_norm` 与连续 `view+flip` RoPE、与 `autocast` 精度对齐的加法浮点 4D 掩码、单/多卡 `npu-smi` 汇总遥测、910A FP16（含先验范数裁剪与 GradScaler 保护）/ 910B BF16 自适应与 HCCL DDP。
   - **大规模数据管线**：`trainer.py` 流式分块写入 `memmap .bin` 控制内存峰值，支持 `best_checkpoint` 自动留存与 `--patience` 饱和早停；`preference.py` 实现无参考模型 SimPO/ORPO 对齐。
