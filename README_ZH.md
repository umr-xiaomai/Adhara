# Adhara Model Open Source

[English](README.md) · [架构与实验记录](ARCHITECTURE.md) · [参与贡献](CONTRIBUTING.md)

**西安花濑科技有限责任公司（StarLifeAI / Adhara Lab）** 持续学习模型家族官方开源仓库，采用 **Apache-2.0** 协议开源。

本仓库统一承载 Adhara 系列的持续学习模型架构、训练与评测流水线、SM89 CUDA/Triton 融合算子、推理与全双工服务栈，以及可复现验证基准——涵盖从零训练的原生基础模型与面向冻结开源大模型的插件式适配发行版。

---

## 模型家族与架构体系

| 路线 | 代码目录 | 当前状态 | 架构与能力说明 |
|---|---|---|---|
| **原生架构 `Adhara-SRG`**（自路由图 · **`Adhara3.1`** 内脑） | [`adhara_core/`](adhara_core/) | **主力旗舰路线** | 从零训练的纯 PyTorch 无固定层自路由基础模型，零外部 LLM、分词器与数据库依赖。驱动 **`Adhara3.1`**（`StarLife-WSV + JEPA + Adhara-SRG` 双层世界大脑），统一动态深度异构序列路由（`SharedLatentKV` 总线上的 `LatentAttnOp` + Gated DeltaNet）、支持在线可写槽与恒定激活量实时扩容（SSE + 页级 INT8 冻结）的 `PagedUnitPool`、双轨无损情景记忆 `SRGEpisodicMemoryBank`（确定性实体槽 + 浅层视觉原型 + 文本槽）、SM89 Triton/FLA 融合算子、`80 ms` 文本全双工（`DuplexBridge` + 零漂移 `WorldStateFrameBridge` + 预留 16 kHz `RawAudioFrameBridge`）及跨卡数 24h 弹性续训。预设含 `adhara3.1_0.5b` / `adhara3_0.5b`（别名 `srg_v4_0.5b`）与 `srg_v4_1.5b`。 |
| **插件发行线 `Adhara-EM`**（情景记忆包） | [`adhara_em/`](adhara_em/) | **成熟开源发行版** | 面向冻结开源 MoE / CausalLM / VLM 的轻量模块化持续适配包（`22–34 MiB` 便携 `brain.pt`），集成跨层 `SharedPagedMemoryBank`、仅看用户输入的 `EMOnlineWriteHead` 与零初始化条件分叉 `ResidualBifurcationAdapter`，经 [`adhara_em/backbones/`](adhara_em/backbones/) 与 [`config/em_presets/`](config/em_presets/) 适配多家族底座。其验证通过的双门控情景记忆机制现已完整原生并入 `Adhara-SRG`（`SRGEpisodicMemoryBank`）。 |

---

## 开源权重发布与技术报告

已通过完整评测与消融验收的开源权重（完整主仓支持 `trust_remote_code=True` 自动挂载，轻量适配包伴随仓沿用 `-BrainPack` 后缀）同步发布于 Hugging Face 与魔搭社区（**Apache-2.0**）：

| 发布模型 | 规格与适配包 SHA-256 | Hugging Face | ModelScope（魔搭） |
|---|---|---|---|
| **`Adhara3-EM-35B-A3B-Qwen4`**（完整自动挂载主仓） | 冻结 `Qwen4-35B-A3B-FP8` + `22.1 MiB` V3.5-ACL `B42` 适配包（`82798643…`） | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4) |
| **`Adhara3-EM-35B-A3B-Qwen4-BrainPack`**（22.1 MiB） | 适合本地已有 `Qwen4-35B-A3B-FP8` 的轻量插件式持续适配包 | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack) |
| **`Adhara3-EM-4B-Qwen3.5`**（完整自动挂载主仓，~8 GiB BF16） | 阶段一 BF16 `Qwen3.5-4B`（297/297 视觉张量零改动）+ `33.9 MiB` 千槽混合适配包：线上主分支 **V4.4**（`fdec3f0f…`，提问误写率 `0.00%`），历史提交保留论文 **V4.3** 快照（`91673697…`） | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5) | [Hoilai/Adhara3-EM-4B-Qwen3.5](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5) |
| **`Adhara3-EM-4B-Qwen3.5-BrainPack`**（33.9 MiB + LoRA） | 轻量插件式持续适配包 + 阶段一身份 LoRA 与确定性合并脚本 `merge4.py`（适配本地 `Qwen3.5-4B`） | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack) | [Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack) |
| **`Adhara3-0.5B` / `Adhara3.1`**（原生 `Adhara-SRG` · `WSV + JEPA + SRG`） | `480.36M → 791.86M` 无层自路由核心（`adhara3.1_0.5b` / `adhara3_0.5b`：`4+6+4` 三明治、`Block AttnRes`、`MTP`、双轨 `SRGEpisodicMemoryBank`、`80 ms` 全双工 + 面向 `StarLife-WSV` / `V-JEPA 2` 的 `WorldStateFrameBridge`） | *预训练队列中* | *预训练队列中* |

**配套技术报告**：
- *Adhara-EM: A Plug-in Continual Adaptation Package for Frozen Large Language Models*（Preprints.org，2026）
- *Adhara-SRG: A Layerless Self-Routing World-Brain Architecture for Dynamic Computation, Live Expansion, and Deterministic Physical Grounding*（工作草稿，2026）

---

## 快速上手

### 1. 本地安装与验证

先为目标硬件安装 PyTorch（推荐 Python 3.11+）：

```bash
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests
python scripts/verify_audit.py --preset tiny
```

### 2. 原生 `Adhara-SRG` 全阶段训练

`scripts/train_srg.py --stage` 支持六种模式：`all | pretrain | sft | meta | episodic | duplex`。

```bash
# 快速端到端冒烟（预训练 + 写入头元训练）
python scripts/train_srg.py --preset tiny --corpus corpus.txt --out-dir work/model --stage all --steps 40 --meta-steps 8 --grad-ckpt

# 阶段 1：从零预训练（支持 WSD 学习率、DDP / FSDP Zero2/3、在线 SSE 扩页）
python scripts/train_srg.py --preset tiny --corpus corpus.txt --stage pretrain --out-dir work/base

# 阶段 2：指令微调 SFT（支持 <MEM> 思考段掩码、WSD 与 halt_head 监督）
python scripts/train_srg.py --stage sft --model-dir work/base --corpus sft.jsonl --out-dir work/sft --lr-schedule wsd --halt-loss-weight 0.2

# 阶段 3a：原生双门控无损情节记忆（SRGEpisodicMemoryBank，零基座漂移）
python scripts/train_srg.py --stage episodic --model-dir work/sft --episodic-file episodes.jsonl --out-dir work/episodic

# 阶段 3b：快权重可写槽元训练（仅看用户输入，禁止回流模型回复）
python scripts/train_srg.py --stage meta --model-dir work/base --meta-file episodes.jsonl --meta-steps 80 --out-dir work/adapted

# 阶段 4：双流文本全双工训练（80 ms 话权控制与 TTS 打断，预留语音码本/原始 PCM 接口）
python scripts/train_srg.py --stage duplex --model-dir work/sft --duplex-file duplex.jsonl --out-dir work/duplex --steps 200 --duplex-freeze-backbone
```

**多卡分片流式预训练与 24h 弹性续训**：

```bash
# 将 Parquet 语料打包为内存映射 uint16 分片
python -B -m scripts.pack_parquet corpus/*.parquet --tokenizer vocab.json --out work/packed

# L40S (SM89) Triton / FLA 算子吞吐与显存测速
python scripts/profile_srg_l40s.py --presets adhara3.1_0.5b --backends auto pytorch --batch-size 4 --seq-len 2048

# 等 FLOPs 四臂对照基准（Dense vs Layered MoE vs SRG v4.4 Static vs SRG v4.4 + 在线 SSE）
python scripts/bench_m2_matched_arms.py --scale m2_150m --packed-dir work/packed --out-dir work/m2 --include-ablations

# 跨 1/2/3/4 卡弹性续训启动脚本（保持全局批大小恒定、完整恢复 AdamW 动量）
bash scripts/launch_srg_elastic.sh
```

- 便携推理目录仅包含 `config.json`、`tokenizer.json` 与 `model.pt`（`adhara_srg_v3` 或 `adhara_srg_v4`），同级生成 `<out-dir>.train_summary.json`。
- 只有经过监督写入头反向传播并记录 `online_write_trained=true` 后才默认开启在线写入，否则 `SRGRuntime` 自动拒绝（除非操作者显式指定 `--force-online-write`）。
- 完整流式恢复、分片校验与扩展参数说明见 [ARCHITECTURE.md](ARCHITECTURE.md)。

### 3. 推理服务、守卫更新与全双工接口

```bash
# 单轮命令行推理（默认零对话历史）
python -m adhara_core.serve --model-dir work/model --prompt "Which route is open?" --no-write

# 启动 HTTP + WebSocket 服务（含确认纠错、闲置原子更新与全双工接口）
python -m adhara_core.serve --model-dir work/model --checkpoint-dir work/live --retention-file guard.jsonl --serve --auto-update-interval 60

curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" -d '{"message":"Which route is open?"}'
curl -X POST http://127.0.0.1:8000/v1/feedback -H "Content-Type: application/json" -d '{"question":"Which route is open?","answer":"west"}'
curl -X POST http://127.0.0.1:8000/v1/update/run
```

加载 `--stage duplex` 权重（`duplex_enabled=True`）时，服务额外开放：
- `POST /v1/duplex/tick` 与 `WS /ws/duplex`：每 tick 输出四类话权动作（`listen` / `speak` / `backchannel` / `yield`）、增量文本、按句切分的 `tts_flushed` 短语（`SentenceChunkedTextSink`）及用户打断时的即时 `abort_tts` 信号。
- 预留的原生语音接口（`AudioCodebookBridge`、免编码器 16 kHz `RawAudioFrameBridge` 与 `DuplexModalityCodec`）位于 [adhara_core/duplex.py](adhara_core/duplex.py)，关闭时第 0 步文本 logits 漂移严格等于 `0.0`。

### 4. 插件式 `Adhara-EM` 命令行（冻结开源大模型）

```bash
python scripts/gen_em_data.py --out-dir work/em_data
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode audit
python scripts/train_adhara_em.py --config config/em_presets/4b_qwen35_1k_mem.json --mode span-router \
  --episodes work/em_data/episodes_train.jsonl --eval-episodes work/em_data/episodes_eval.jsonl \
  --feature-cache work/em_cache.pt --queue-size 0 --update-weight 0.6 --repel-weight 0.0 \
  --query-neg-weight 0.75 --self-align-weight 0.30 --sem-preserve-weight 0.20 --brain-out work/em_brain
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode eval \
  --brain-in work/em_brain --eval-episodes work/em_data/episodes_eval.jsonl
```

JSON 预设位于 [`config/em_presets/`](config/em_presets/)（`35b_a3b_qwen4.json`、`4b_qwen35_1k_mem.json`、`4b_qwen3_1k_mem.json`），`transformers` 仅在 `load_hf_base()` 内惰性导入。

---

## 核心架构与预设（`Adhara-SRG`）

```mermaid
flowchart TD
    In["输入 Token + 3D M-RoPE + 可选全双工 / 世界状态桥接"] --> Emb["tok_emb x(0) & 球面初始路由 r(0)"]
    Emb --> Pre["可选 Prelude 固定前缀阶段 FixedStageOp"]
    Pre --> LoopStart

    subgraph GraphLoop["无固定层自路由核心 (AdharaSRG._run_step)"]
        LoopStart["路由步 s = 0 .. S_act - 1 (+ StepConditioning)"] --> KVBus["SharedLatentKV 潜态总线: Z(s) = W_kv RMSNorm(x)"]
        KVBus --> SeqOps["SequenceOpPool: Top-K LatentAttnOp (p-RoPE, V-Norm) + Gated DeltaNet"]
        SeqOps --> UnitNorm["unit_in_norm(x + dx_seq / sqrt(S_act))"]
        LoopStart --> ResCore["ResidualCore (共享 SwiGLU)"]
        UnitNorm --> UnitPool["PagedUnitPool: Paired Exclusion + 锁定/可写配额 + Triton 分组矩阵乘"]
        SeqOps --> DualUpdate["双轨更新: x 残差累加 & r 球面动量转移 (E_i h_i + Revisit Damping)"]
        UnitPool --> DualUpdate
        ResCore --> DualUpdate
    end

    DualUpdate --> Coda["StepAttnRes + 可选 Coda + LM Head (+ MTP / MoR / DuplexAction)"]

    subgraph Continual["统一持续学习与在线结构演化"]
        EMBank["SRGEpisodicMemoryBank: 双门控 write/update + IDF 混合重排 (1K+ 槽)"] -.->|"原生无损记忆"| Coda
        User["仅用户发言（绝不回流回复）"] --> WriteHead["OnlineSlotWriteHead (尾端条件 + m=0 背景槽)"]
        WriteHead -->|"限幅 Delta 更新 (V, E, k)"| UnitPool
        Updater["OfflineUpdater: 闭式 dE_i / 定向 SSE + RetentionGuard"] -->|"原子提交或逐位回滚"| UnitPool
        SSE["在线 SSE grow_page() (Oja 正交轴) & UnitPage INT8 冻结"] -->|"激活量恒定"| UnitPool
    end
```

### 官方 `Adhara-SRG` 模型预设

| 预设 | 词表 | 宽度 (`d`) | 步数 *(前+核+后)* | 序列算子 (`K_s`) | 页数 × `B` (`r`, `K`) | 初始 → 最大参数 | 说明 |
|---|---:|---:|---|---|---|---:|---|
| `tiny` | 512 | 128 | `6` | `2A+2D (1)` | `2→6 × 32 (16, 8)` | `0.83M → 1.68M` | CPU 单元测试与审计 |
| `small` | 8,192 | 256 | `10` | `3A+3D (1)` | `3→9 × 256 (24, 16)` | `18.91M → 49.06M` | 单卡沙盒（Sprints 1–6） |
| `verify_0.1b` | 32,768 | 512 | `16` | `6A+2D (1)` | `3→11 × 512 (32, 32)` | `102.58M → 312.56M` | 公开验证参考规模 |
| **`adhara3_0.5b`**（别名 `srg_v4_0.5b`） | 49,152 | 1,024 | `4+6+4` | `2A+2D (2)` | `6→12 × 128 (128, 16)` | **`480.36M → 791.86M`** | 主力 L40S 旗舰预设（`Block AttnRes`、`p-RoPE/V-Norm`、`step_conditioning`、`MTP`、`MoR`、`SRGEpisodicMemoryBank`） |
| **`srg_v4_1.5b`** | 49,152 | 1,536 | `4+8+4` | `2A+2D (2)` | `14→24 × 128 (128, 20)` | **`1.43B → 2.20B`** | 多卡 L40S 进阶规模 |
| `assistant_1.5b_128k` | 32,768 | 1,024 | `16` | `2A+6D (1)` | `14→32 × 512 (64, 128)` | `1.53B → 3.40B` | 128K 滑窗摘要估算规模 |
| `scale_10b` | 65,536 | 2,560 | `24` | `6A+10D (2)` | `10→16 × 1024 (128, 64)` | `11.01B → 17.15B` | 集群级理论规模投影 |

---

## 核心实证摘要与完整归档导航

全部逐随机种子原始表格、消融记录、诚实负结果与复现命令均完整保留在 [ARCHITECTURE.md](ARCHITECTURE.md)：

| 实证维度 | 已验证核心结果与明确边界 | 完整记录 |
|---|---|---|
| **0.3B 双语在线 SSE 生长**（907M tokens） | 在恒定 `27.82M` 激活上界下通过 8 次在线分裂从 `93.44M` 扩容至 `277.17M`（`3 → 10` 页），单次瞬时 `|ΔPPL| ≤ 0.094`；零样本步数外推 `S=8 → 10` 进一步降低中英文 Wiki PPL；关闭路由转移翻转 `81.83%` 路由。 | [技术报告](CITATION.cff) |
| **单卡 L40S SM89 算子（v4.0–v4.2）** | 单发 BF16 Triton + FLA Gated DeltaNet 将 0.5B 吞吐推至 **`15,974.9 tok/s`**（PyTorch 的 `3.00×`，`30.30 GiB`，loss 差 `1.91e-6`，119 张量梯度余弦 `0.999691`），定位 PyTorch 2.11 `torch._grouped_mm` 在 SM89 上的 `6.9×` 小核退化；121 组 AdamW 状态弹性续训位级一致。*（v4.4 融合 Gather-UG/VE 与 Chunked CE 算子已完成 CPU 单测，待 L40S 实测。）* | [ARCHITECTURE §12.6](ARCHITECTURE.md#126-adhara-srg-v4-l40s-pretraining-kernel-acceleration-and-architectural-upgrades) |
| **多跳组合编辑与因果验证**（Sprint 2，3 种子） | 25 次连续冷启编辑下，闭式 $\Delta E_i$ 达到 **`100%`** 直答/推理/改写准确率（旧答 `0/75`、对照 `90/90`），梯度 SSE 仅 `1.3%`；断边消融使推理 `105/105 → 1/105` 而直答维持 `105/105`。 | [ARCHITECTURE §6](ARCHITECTURE.md#6-compositional_v2) |
| **分页短语跃迁与在线写入**（Sprints 4–5） | 6 种子情境变化写入达到 **`67/72`** 即时与 **`67/72`** 自主冷启正确（确认后 `71/72`），假设与闲聊误写均为 `0/72`、对照漂移 `0/288`。诚实边界：旧版 v4.4 前模型在 WikiText-103 仍有 `+1.60%`–`+3.62%` PPL 差距（直接驱动了 `adhara3_0.5b` 重平衡）。 | [ARCHITECTURE §10–11](ARCHITECTURE.md#11-sprint-5-experiments) |
| **冻结底座插件适配（`Adhara-EM`）** | 覆盖 35B-A3B 稀疏 MoE（`22.1 MiB`，B42 单事实 Gemini 盲评 `91.67%`，召回题 `282/282` 逐 Token 一致）与 4B 混合 VLM（`33.9 MiB`，297/297 视觉张量零改动，V4.4 提问误写 `0.00%`）。 | [ARCHITECTURE §12.4](ARCHITECTURE.md#124-pragmatic-adhara-em-track-and-backbone-plugins) |

### 受控基线对照（`bench_three_arm.py`）

使用同一纯训练集 ByteBPE 词表与 `<BOS>` 文档隔离边界，同口径对比 `Dense Transformer`、`Layered MoE`、`Adhara-SRG` 静态版与 `Adhara-SRG + 在线 SSE`：

```bash
python -m pip install pyarrow
python scripts/bench_three_arm.py --text-file corpus.txt --include-sse-growth
```

---

## 核心模块与文档导航

| 路径 | 说明 |
|---|---|
| [README.md](README.md) | 英文主文档 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 完整架构规范、Mermaid 数据流与 Sprint 1–6 / Post-Sprint-5 原始实验账本 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 贡献指南、纯 PyTorch / 零正则红线与 PR 检查清单 |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`、特殊 Token 与全套预设（`tiny`、`small`、`verify_0.1b`、`adhara3_0.5b`、`srg_v4_1.5b`、`assistant_1.5b_128k`、`scale_10b`） |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `RMSNorm`（`F.rms_norm`）、3D/比例 `M-RoPE`、无参 Value RMSNorm、`LatentAttnOp`、`DeltaRecurrentOp`、`SequenceOpPool`、`SharedLatentKV` |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `UnitPage`、`PagedUnitPool`、零同步分组分发、`Paired Exclusion`、双态槽位配额、SSE 与 INT8 页冻结 |
| [adhara_core/kernels.py](adhara_core/kernels.py) | SM89 Triton 融合算子（Gather-UG、Norm-SwiGLU-Gate、VE Scatter-Add）、`torch._grouped_mm`、FLA Gated DeltaNet 与 `chunked_linear_ce_zloss` |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`、`FixedStageOp`、`StepAttnRes`、`MultiTokenPredictor`（`generate_speculative`）、`ResidualCore`、`OnlineSlotWriteHead`、`halt_head`、便携权重 I/O |
| [adhara_core/episodic_memory.py](adhara_core/episodic_memory.py) | 原生 `SRGEpisodicMemoryBank`（双门控 `write_beta`/`update_beta`、拒召空槽、IDF 混合重排与无损固化） |
| [adhara_core/duplex.py](adhara_core/duplex.py) | `DuplexBridge`、`DuplexSession`、`SentenceChunkedTextSink`、`AudioCodebookBridge`、免编码器 `RawAudioFrameBridge`、`DuplexModalityCodec` |
| [adhara_core/bifurcation.py](adhara_core/bifurcation.py) · [skill_location.py](adhara_core/skill_location.py) · [skill_training.py](adhara_core/skill_training.py) · [skill_eval.py](adhara_core/skill_eval.py) | 局部技能分叉子单元表（`BifurcationChildren`）与隔离训练/冷启守卫 |
| [adhara_core/contextual.py](adhara_core/contextual.py) · [updater.py](adhara_core/updater.py) | 连续短语跃迁、闭式 $\Delta E_i$、`OfflineUpdater`、定向 SSE 与 `RetentionGuard` 原子回滚 |
| [adhara_core/trainer.py](adhara_core/trainer.py) · [training_state.py](adhara_core/training_state.py) · [streaming.py](adhara_core/streaming.py) | `train_with_expansion`、`train_sft`、WSD 学习率、DDP/FSDP、跨卡弹性状态保存与内存映射分片流 |
| [adhara_core/serve.py](adhara_core/serve.py) · [audit.py](adhara_core/audit.py) · [baselines.py](adhara_core/baselines.py) | 单轮与全双工 HTTP/WS 服务、结构与因果路由审计，以及同边界 `Dense` / `LayeredMoE` 对照模型 |
| [adhara_core/tokenizer.py](adhara_core/tokenizer.py) · [corpus.py](adhara_core/corpus.py) · [device_utils.py](adhara_core/device_utils.py) · [numerics.py](adhara_core/numerics.py) | 零正则字节级 `ByteBPETokenizer`、打包语料加载、多硬件抽象与数值工具 |
| [adhara_core/replay.py](adhara_core/replay.py) · [docs/gwt_reuse_research.md](docs/gwt_reuse_research.md) | 隔离的 GWT/Eden 研究记录（由 `tests/test_gwt_research_isolation.py` 与默认训练隔离） |
| [adhara_em/](adhara_em/) · [config/em_presets/](config/em_presets/) | 成熟 `Adhara-EM` 插件式持续适配模块、基座插件注册表与 JSON 预设 |
| [scripts/](scripts/) | 训练、测速与评测脚本（`train_srg.py`、`profile_srg_l40s.py`、`launch_srg_elastic.sh`、`pack_parquet.py`、`bench_three_arm.py`、`bench_transfer.py`、`train_adhara_em.py`、`verify_audit.py`） |
| [tests/](tests/) | 回归测试与架构防火墙（`test_source_policy.py`、`test_srg_core.py`、`test_srg_v4_upgrades.py`、`test_srg_duplex.py`、`test_adhara_em.py`、`test_sft_fsdp_halt.py`、`test_sprint6a.py`、`test_gwt_research_isolation.py`） |
| [LICENSE](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff) | 官方 Apache-2.0 协议、强制归属声明与学术引用元数据 |

---

## 开源协议、归属与学术引用

- **开源协议**：采用官方标准 [Apache License 2.0](LICENSE)。依据协议第 4 条，任何二次分发或衍生作品必须附带协议副本、显著标注修改文件，并完整保留 [NOTICE](NOTICE) 中的版权与归属声明。
- **学术规范与现有技术说明**：欢迎高校与研究团队复现或作为基线对比。请按 [CITATION.cff](CITATION.cff) 规范明确标注出处与配套技术报告，严禁抹除版权/归属声明或将已公开架构冒充原创成果。本仓库全部公开提交记录、Release 标签与预印本均构成具公开时间戳的全球现有技术（Prior Art）。
