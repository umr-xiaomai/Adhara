# Project Adhara · Adhara-SRG 3.0

[English](README.md) · [架构与实验记录](ARCHITECTURE.md) · [参与贡献](CONTRIBUTING.md)

Adhara-SRG 是用 PyTorch 从零训练的自回归语言模型。每个 Token 可以在多步计算中选择不同的序列算子和计算单元。单元的内容输出 `V` 更新当前表示，转移输出 `E` 影响下一步选路。

默认只用本轮输入和模型权重生成回答。可选的会话状态只跨轮保留固定大小的递归矩阵。启用写入后，模型先回答，再根据本轮用户输入修改可写槽。服务支持确认纠错、闲置更新和自动保存。普通聊天产生的候选不会自动充当训练答案。

## 双轨定位：原生 Adhara-SRG 与开源嫁接 Adhara-EM

本仓库同时维护两条**职责严格隔离**的技术路线：

- **原生路线 `Adhara-SRG`（`adhara_core/`，命名 `Adhara-<数字>`）**：从零训练的纯 PyTorch 无固定层自路由架构，严格保持零外部 LLM、分词器与数据库依赖；现已覆盖预训练（含面向 L40S 的 v4 预设 `srg_v4_0.5b` / `srg_v4_1.5b`，支持 Huginn/LOOM 前后三明治与输入重注入、MoR 逐 Token 早退、可选 Triton/`torch._grouped_mm` 与 FLA Gated DeltaNet 加速、以及 2/3/4 卡 24h 弹性无缝续训）、SFT（`--stage sft`）、情景写入元训练（`--stage meta`）、原生 EM 双门控无损情节记忆（`--stage episodic`）、局部技能分叉与可选文本全双工（`--stage duplex`，并预留原生语音多码本接口）。
- **开源插件路线 `Adhara-EM`（`adhara_em/`，命名 `Adhara-EM-<模型参数>` / `Adhara3-EM-*`）**：在算力受限时，直接将 Adhara 的持续适配模块（零初始化跨层共享 `SharedPagedMemoryBank`，支持双门写入/事实修订覆写及面向千槽容量的稠密粗排门控 IDF 词法混合重排；仅看用户输入的 `EMOnlineWriteHead`；零初始化条件残差局部分流 `ResidualBifurcationAdapter`）挂载到**冻结的开源 MoE 或稠密 CausalLM/VLM 基座**上。通过 `adhara_em/backbones/` 模块化插件注册表（`Qwen4MoeBackboneAdapter` + 通用 `BackboneAdapter`）自动适配不同模型家族；支持通过 `--config config/em_presets/*.json`（`35b_a3b_qwen4.json`、`4b_qwen3_1k_mem.json`、`4b_qwen35_1k_mem.json`）或内置 `--preset`（`35b_a3b`、`35b_a3b_q36`、`4b_qwen3`、`4b_qwen3_1k`、`tiny_test`）切换配置。

| 对比项 | 原生 `Adhara-SRG` (`adhara_core/`) | 开源嫁接 `Adhara-EM` (`adhara_em/`) |
|---|---|---|
| 命名规则 | `Adhara-<数字>` | `Adhara-EM-<模型参数>` / `Adhara3-EM-*` |
| 基座来源 | 从零自研预训练 | 冻结开源 MoE / CausalLM / VLM（仅在 `load_hf_base()` 内惰性导入 `transformers`） |
| **EM 多了什么** | — | 用约 1% 算力直接获得强双语/代码/推理底座与长上下文；第 0 步 **0.00% 漂移**；单用户独立便携适配包文件 `brain.pt`（35B-A3B 仅 **22.1 MiB**，4B 预设可扩展至 1,024 可写槽位） |
| **EM 少了什么** | — | 失去无固定层自路由图（退回固定 `L` 层堆叠）、失去逐 Token 动态深度与 `halt_head` 自适应早停、不再拥有从零训练的独立权重与词表 |

```bash
# 原生 SRG 官方 SFT（支持 <MEM> 思考掩码、WSD 学习率、可选 FSDP 与 halt_head 训练）
python scripts/train_srg.py --stage sft --model-dir work/base --corpus sft.jsonl --out-dir work/sft --lr-schedule wsd --halt-loss-weight 0.2

# 原生 SRG 文本全双工训练（双流话权控制 + TTS 实时打断）
python scripts/train_srg.py --stage duplex --model-dir work/sft --duplex-file duplex.jsonl --out-dir work/duplex --steps 200 --duplex-freeze-backbone

# Adhara-EM：通过 JSON 预设适配 35B-A3B MoE 或 4B 千槽记忆模型
python scripts/gen_em_data.py --out-dir work/em_data
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode audit
python scripts/train_adhara_em.py --config config/em_presets/4b_qwen35_1k_mem.json --mode span-router --episodes work/em_data/episodes_train.jsonl --eval-episodes work/em_data/episodes_eval.jsonl --feature-cache work/em_cache.pt --queue-size 0 --update-weight 0.6 --repel-weight 0.0 --query-neg-weight 0.75 --self-align-weight 0.30 --sem-preserve-weight 0.20 --brain-out work/em_brain
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode skill-evolve --brain-in work/em_brain --skills skills.jsonl --anchors anchors.jsonl --brain-out work/em_brain_v2
python scripts/train_adhara_em.py --config config/em_presets/35b_a3b_qwen4.json --mode eval --brain-in work/em_brain_v2 --eval-episodes work/em_data/episodes_eval.jsonl
```

### 开源权重发布：`Adhara3-EM-35B-A3B-Qwen4` 与 `Adhara3-EM-4B-Qwen3.5`

两款通过完整盲评与消融验收的 Adhara-EM 开源权重（配套技术报告《Adhara-EM：面向冻结大语言模型的轻量插件式持续适配包》，均支持 `trust_remote_code=True` 自动挂载，Apache-2.0 协议；轻量适配包伴随仓沿用 `-BrainPack` 后缀）已同步发布至 Hugging Face 与魔搭社区：

| 发布形态 | 规格与适配包 SHA-256 | Hugging Face | ModelScope（魔搭） |
|---|---|---|---|
| **`Adhara3-EM-35B-A3B-Qwen4`**（完整自动挂载主仓） | 冻结 `Qwen4-35B-A3B-FP8` + `22.1 MiB` V3.5-ACL `B42` 适配包（`82798643…`） | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4) |
| **`Adhara3-EM-35B-A3B-Qwen4-BrainPack`**（22.1 MiB 适配包） | 适合本地已有 `Qwen4-35B-A3B-FP8` 的轻量插件式持续适配包 | [hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-35B-A3B-Qwen4-BrainPack) | [Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-35B-A3B-Qwen4-BrainPack) |
| **`Adhara3-EM-4B-Qwen3.5`**（完整自动挂载主仓，~8 GiB BF16） | 阶段一 BF16 `Qwen3.5-4B`（297/297 视觉张量零改动）+ `33.9 MiB` 千槽混合适配包：线上主分支 **V4.4**（`fdec3f0f…`，提问误写率 `0.00%`），历史提交保留论文 **V4.3** 快照（`91673697…`） | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5) | [Hoilai/Adhara3-EM-4B-Qwen3.5](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5) |
| **`Adhara3-EM-4B-Qwen3.5-BrainPack`**（33.9 MiB 适配包 + 阶段一 LoRA） | 轻量插件式持续适配包 + 阶段一身份 LoRA 与确定性合并脚本 `merge4.py`（适配本地 `Qwen3.5-4B`） | [hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack](https://huggingface.co/hoilai-ltd/Adhara3-EM-4B-Qwen3.5-BrainPack) | [Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack](https://modelscope.cn/models/Hoilai/Adhara3-EM-4B-Qwen3.5-BrainPack) |

## 安装和运行

先为目标设备安装 PyTorch，使用 Python 3.11 或更高版本。

```bash
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests
python scripts/verify_audit.py --preset tiny
```

## 训练主干和写入头

准备 `corpus.txt` 或语料目录。第一条命令完成全部训练，后两条演示如何分阶段运行。

```bash
python scripts/train_srg.py --preset tiny --corpus corpus.txt --out-dir work/model --stage all --steps 40 --meta-steps 8 --grad-ckpt
python scripts/train_srg.py --preset tiny --corpus corpus.txt --stage pretrain --out-dir work/base
python scripts/train_srg.py --stage meta --model-dir work/base --meta-file episodes.jsonl --meta-steps 80 --out-dir work/adapted
```

- `--stage` 支持 `all | pretrain | sft | meta | duplex | episodic`。`--stage all` 默认先做语言建模，再做 8 步元训练；`--stage pretrain` 只预训练；`--stage sft`、`--stage meta`、`--stage duplex` 与 `--stage episodic` 均从 `--model-dir` 读取原权重和分词器。
- `--stage episodic` 在冻结 SRG 隐状态上训练原生 EM 风格 `SRGEpisodicMemoryBank`（对称双塔 + 拒召空槽 + 双门 `write_beta`/`update_beta` 非对称覆写阈值 `0.80/0.97` + 稠密粗排门控 IDF 词法混合重排），零基座漂移（`--episodic-file`、`--episodic-epochs`、`--episodic-lr`）。
- **SRG v4 L40S 预训练与 2/3/4 卡弹性续训**：新增 `srg_v4_0.5b`（`499.66M → 811.24M`，计算激活 `166.05M`）与 `srg_v4_1.5b`（`1560.60M → 2724.84M`，计算激活 `415.26M`）预设，集成 Huginn/LOOM 前后三明治与输入重注入（`--prelude-steps`、`--coda-steps`、`--input-injection`）、MoR 逐 Token 早退（`--mor-token-exit`）、零同步 CUDA 分发后端（`--kernel-backend auto|triton|grouped_mm|pytorch` + 可选 `fla` Triton Gated DeltaNet + `--sparse-seq-dispatch`）、跨卡数弹性续训（`--elastic-resume`，在保持全局批大小不变的前提下跨 2/3/4 卡无损恢复 AdamW 动量，并支持 WSD 平台期动态调整总步数）及 24h 抢占前安全存盘（`--max-wall-minutes 1380` + `SIGUSR1`/`SIGTERM`）。配套测速与启动脚本见 `scripts/profile_srg_l40s.py` 与 `scripts/launch_srg_elastic.sh`。
- `--stage sft` 只监督助手回复（并可通过 `--think-loss-weight` / `--no-supervise-thinking` 控制 `<MEM>` 思考段权重），支持 `--lr-schedule cosine|wsd`、`--halt-loss-weight` 与多卡 `--parallelism ddp|fsdp_zero2|fsdp_zero3`（预训练同样支持 FSDP 与 `--resume-weights-only`）。
- `--stage duplex` 为已有 SRG 挂载零初始化的 `DuplexBridge`（`duplex_enabled=True`），训练双流文本全双工与四类话权动作（`LISTEN` / `SPEAK` / `BACKCHANNEL` / `YIELD`）。`--duplex-file` 接受每行一条 JSONL（含 `user_text`、`assistant_text`，可选 `interrupt_text`、`interrupt_after_tokens`、`post_interrupt_text`、`backchannel_text`），支持 `--duplex-tick-ms`（默认 `80`）、`--duplex-freeze-backbone`、`--duplex-control-weight`、`--duplex-yield-weight`，以及为未来原生语音预留的 `--duplex-audio-codebooks` 与 `--duplex-audio-vocab-size`。
- `--meta-file` 接受 JSONL，每行一条教学样本。省略时，脚本用训练问答或原文前后段构造重建任务。默认任务能训练写入链路，判断事实、假设和闲聊的能力仍需单独测量。
- `--meta-lr` 默认 0.0001，`--meta-seq-len` 默认 128，两个阶段共用批大小。旧路径可同时训练写入头和其他可训练参数。分页路径的元训练只更新写入头。留出题不得用于两个阶段的训练。

`episodes.jsonl` 可以包含应写和应忽略的样本。`should_write=false` 训练写入抑制，`distractor` 可选。

```jsonl
{"teach":"The west route is open.","query":"Which route is open?","answer":"west","distractor":"east","should_write":true}
{"teach":"Suppose the east route were open.","query":"Which route is open?","answer":"west","should_write":false}
```

只有完成元训练并观察到监督批次向写入头提供非零梯度后，才会在 `model.pt` 中记录 `online_write_trained=true`。该标志记录训练经历，写入质量要另行评估。导出目录包含 `model.pt`、`config.json` 和 `tokenizer.json`，训练报告位于同级的 `<out-dir>.train_summary.json`。

```bash
python -m adhara_core.serve --model-dir work/model --prompt "Which route is open?" --no-write
python scripts/verify_audit.py --model-dir work/model
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```

`SRGRuntime` 读取到标志为假或缺少标志的旧权重时，默认关闭写入并提示。普通请求传 `allow_write=true` 也无法解锁。只有操作者显式指定 `--force-online-write` 才能允许实验性写入。`--no-write` 和单次请求的 `allow_write=false` 始终有效。`GET /api/status` 返回训练和写入状态。单次命令行对话结束后不会自动保存。

### 流式训练和恢复

用模型配套的字节 BPE 词表打包训练集。下面的命令需要两张可见的 CUDA 卡。单进程运行时将 `torchrun --standalone --nproc-per-node=2` 替换为 `python`。

~~~bash
python -B -m scripts.pack_parquet corpus/*.parquet --tokenizer vocab.json --out work/packed
torchrun --standalone --nproc-per-node=2 scripts/train_srg.py \
  --shards work/packed/*.bin --tokenizer work/packed/tokenizer.json \
  --stage pretrain --preset verify_0.1b --device cuda --dtype bf16 \
  --batch-size 8 --seq-len 128 --grad-accum 2 --steps 1000 \
  --routing-steps 8 --top-k-units 158 --unit-rank 12 --diverse --balance-key-budget \
  --span-top-k 2 --span-content-dim 64 --span-search-bands 1 --write-context-gate \
  --fast-dispatch --grad-ckpt --checkpoint-segment 1 \
  --expansion-steps 300,600 --freeze-after 4 \
  --training-state work/training.pt --save-every 100 --out-dir work/base
~~~

- 每个进程只读全局批次中属于自己的区段。读取器按 4 MiB 窗口映射文件，另需批次张量和分片元数据。打包内存还受最长一行和 Arrow 批次大小影响。十亿 Token 稀疏文件测试覆盖窗口切换和末尾回绕。
- 续训时在原命令后追加 `--resume work/training.pt`。计划中断可加 `--stop-after 400`，保留原总步数。词表、分片内容与顺序、进程数、架构和训练计划须一致。首次保存及每次恢复都要扫描分片计算哈希。
- 只有 rank 0 原子替换训练状态文件。文件保存模型、分页和冻结状态、AdamW 一二阶矩、调度参数、训练步数、缩放器，以及各进程的随机状态、探针和分片游标。推理目录单独导出。预训练后可用单进程运行 `--stage meta --model-dir work/base --meta-file episodes.jsonl --align-writer`，需提供标注过的写入与抑制样本。
- 同一软硬件环境下如需严格复现，首次训练和续训都加 `--deterministic`。`--balance-key-budget` 在扩页后减少计算单元席位，给额外路由键留出预算。示例配置从 3 页的每步 158 席扩到 11 页时会降到每步 130 席。
- `--attention-window 128 --summary-block 128` 开启局部窗口和历史块压缩。两项均设为 0 则沿用完整注意力。`--fast-dispatch` 开启分组计算，默认保留原生 PyTorch 路径。

## 确认纠错和后台更新

`guard.jsonl` 和 `corrections.jsonl` 每行各放一条 `{"question":"...","answer":"..."}`。前者是独立的验收题，后者是已确认纠错。两者的问题必须分开。下面的 HTTP 请求用于运行中的服务，最后一条命令演示独立的批量更新。

~~~bash
python -m adhara_core.serve --model-dir work/model --checkpoint-dir work/live --retention-file guard.jsonl --serve --auto-update-interval 60
curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" -d '{"message":"Which route is open?"}'
curl -X POST http://127.0.0.1:8000/v1/feedback -H "Content-Type: application/json" -d '{"question":"Which route is open?","answer":"west"}'
curl -X POST http://127.0.0.1:8000/v1/update/run
python -m adhara_core.serve --model-dir work/model --checkpoint-dir work/offline --retention-file guard.jsonl --update-run --feedback-file corrections.jsonl
~~~

- 服务监听本机 8000 端口，一个实例共享一套权重。普通聊天只在允许写入且实际写槽时记录用户输入、写入强度和槽数。候选和已确认纠错各有独立的内存队列。模型生成时无法访问这两个队列。
- `/v1/feedback` 表示操作者明确确认答案。手动触发一次处理一条。闲置调度默认关闭，开启后每隔指定秒数检查一次。队列不会跨进程保存。用 `GET /api/status` 查看数量、版本和最近结果。
- 后台从上次提交的可写槽状态开始，在副本上更新。验收同时检查损失、纠错的完整生成结果和原来答对的保留题。通过后原子发布并切换模型。确认反馈路径会丢弃未确认的临时槽。拒绝时丢弃该次纠错，遇到并发写入或运行异常时保留队首待重试。重启时把 `--model-dir` 指向已发布目录。

### 文本全双工与预留语音接口

加载经过 `--stage duplex` 训练的权重（`duplex_enabled=True`）时，`adhara_core/serve.py` 在 `/api/chat` 之外同步提供两套实时全双工接口：

- `POST /v1/duplex/tick`：按 `session_id` 驱动持久 `DuplexSession`，接收增量用户输入文本、静默/吐字排空（`drain=true`）或可选 `audio_codes`，按步返回话权动作（`listen`、`speak`、`backchannel`、`yield`）、增量输出文本、由 `SentenceChunkedTextSink` 切分好的低延迟 `tts_flushed` 短语，以及用户插话时的即时 `abort_tts` 信号。
- `WS /ws/duplex`：基于同一 `DuplexSession` 的 JSON 全双工 WebSocket 通道；在线记忆写入仍严格限定在用户发言结束后的静默边界，且只读取用户侧 Token，助手发言绝不回流写入头。
- `GET /api/status` 返回 `duplex_enabled`、`duplex_tick_ms`、`duplex_audio_codebooks` 和 `duplex_sessions`。后续接入流式语音 RVQ 编解码器时，可直接实现 [adhara_core/duplex.py](adhara_core/duplex.py) 中预留的 `DuplexModalityCodec` 协议与 `AudioCodebookBridge`，无需改动 SRG 主干。

## Sprint 5 · 同权重验证与预训练准备

**正式预训练验收尚未通过。** 单卡服务器上 117 项实现测试全部通过。当前模型仍需改善语言建模和连续编辑后的迁移。六种子写入头实验和三种子联合实验使用不同主干。[完整实测、消融和复现命令](ARCHITECTURE.md#11-sprint-5-experiments)列出了各组差异。

联合实验中，每个种子的 WikiText-103、对话与连续编辑从同一份权重开始。两组取训练集前 30,000 行，语言训练使用相同的 542 批数据。分页模型压缩地址、加宽共享前馈层，混合门从零开始。预热后，辅助损失只更新词嵌入与寻址模块。激活统计包括全部路由键。对话纠错要同时答对直接题、显式推论和省略关系的推论。连续编辑只给纠正后的原子前提，不用校准集或保留探针。

| 种子 | 静态 → 分页 PPL | 相对变化 | 激活差异 | 即时 / 自主冷启，各 12 次 | 50 连改后显式 / 省略，各 50 题 |
|---:|---:|---:|---:|---:|---:|
| 42 | 39.3815 → 41.0508 | +4.24% | −0.35% | 11 / 11 | 50 / 50 |
| 43 | 39.9873 → 41.6917 | +4.26% | −0.12% | 12 / 12 | 41 / 41 |
| 44 | 39.6397 → 40.5688 | +2.34% | −0.55% | 10 / 10 | 47 / 49 |

平均 PPL 上升 3.62%。即时与自主冷启均为 33/36。两类推论分别为 138/150、140/150，低于 97% 目标。另一组同时提高两边词嵌入和前馈层学习率，平均 PPL 差距缩到 1.60%，推论降到 134/150、131/150。所有配置都未同时达标。

- 只重训 Sprint 4 六份权重的写入头，即时纠错 67/72，自主冷启 67/72，确认冷启 71/72。假设句、闲聊误写各 0/72。自主提交前会比较可写态和锁定态的续写，发现不一致即回滚。该检查能发现部分写入失真，无法判断事实真假。
- 在 1,024 与 10,240 个单元上，INT8 全量扫描配合浮点精排，每个种子在陌生方向均召回 384/384 个 Top-4 席位。实测 GPU 浮点精确搜索更快。把容量压到 36 或 50 个锁定单元再连续编辑 200 次，局部逆矩阵在两档各多答对 2 道显式推论，但各少保留 6、10 道控制题。默认更新使用单位阵。
- 分页模型经历 0、10、25、50 个规则后，给出 8 条新规则示例，未见输入分别答对 30、24、26、26 题，每组 192 题。最后一组不给示例也能答对 26 题，尚未观察到稳定的学习加速。
- 固定批次 8 × 512 时，分组计算让 8 步和 16 步主干分别提速 1.26 倍和 1.11 倍。单张 RTX 3080 Ti 在 48 × 128 下，8 步主干平均 3,307 tok/s。完整分页短语模型激活约 50M，104M 和 313M 两端分别为 1,612 和 413 tok/s，未达到 5 倍目标。单卡确定性 BF16 和双进程 CPU Gloo 的断点续训都逐项对齐。八卡工期按情景估算，多卡 GPU 仍待实测。

## Sprint 4 · 分页短语转移

在 `scripts/train_srg.py` 中传入 `--span-top-k 2` 即可启用分页路径。要复现实验中的联合训练和写入头课程，请运行[完整实验流程](ARCHITECTURE.md#reproducing-the-joint-experiment)。写入头和跨跳推理共用同一批分页短语单元。每步从上下文得到关系地址，选择 K 个单元，连续隐向量传给下一步。离线纠错使用逐单元的小矩阵做局部更新。二阶统计只用训练族的 288 道原子题。旧稠密路径保留给历史权重。

服务默认各轮独立。启动时加 `--session-capacity 8`，请求带 `session_id` 即可延续递归矩阵。确认路径依次调用 `/v1/feedback` 和 `/v1/update/run`。已元训练的分页模型可用 `POST /v1/update/run?autonomous=true` 直接沉淀可写槽，也可配合 `--auto-update-interval` 和 `--auto-consolidate` 开启闲置自动沉淀。发布会清空会话。重构通过仍可能写入错误内容。

下表每组 12 次独立试验，三项依次为直接题、显式跨跳和省略关系跨跳的完全匹配数。每个种子的陈述和纠错均触发 12/12 次。即时追问只保留当次用户写入，禁用历史文本、会话态和答案标签。两条冷启动路径从相同纠错独立运行。最后两列为各 12 次输入中的误写次数。

| 种子 | 陈述即时 | 纠错即时 | 自主冷启 | 确认冷启 | 假设 | 闲聊 |
|---|---|---|---|---|---:|---:|
| 42 | 12 / 12 / 11 | 12 / 12 / 12 | 10 / 10 / 10 | 11 / 11 / 11 | 0 | 0 |
| 43 | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 0 |
| 44 | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 0 |
| 45 | 9 / 9 / 9 | 9 / 9 / 9 | 9 / 9 / 9 | 12 / 12 / 12 | 0 | 0 |
| 46 | 11 / 11 / 11 | 11 / 11 / 11 | 11 / 11 / 11 | 12 / 12 / 12 | 0 | 0 |
| 47 | 11 / 11 / 11 | 11 / 11 / 11 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 1 |

三题全对的次数分别为即时纠错 63/72、自主冷启 60/72、确认冷启 71/72。三条路径的同人其他关系各有 0/288 个回答发生变化，原本答对的 287 题全部保持。种子 47 的一次问候改错了一道主管题。自主路径 72 次都通过了重构验收，其中 12 次未完全匹配，含 2 次仅多出前导空格。确认路径拒绝 1 次，按原权重冷启动计分。测试使用每类两种留出的合成句式、已学过的原子实体和四位置输出窗口。开放域对话仍待验证。

连续修改实验每轮只提供一条原子前提的纠正答案，清空可写槽后用独立进程冷加载。A 无保留探针，B 用另外 143 条原子题验收。各轮按直接题 / 显式推论 / 省略关系推论列出命中数，分母为当轮累计请求数。后五列均为第 50 轮的显式 · 省略结果。控制保持只统计原本答对的未改题。同人串扰统计同一人物其余未改关系中由对变错的推论及改写。首改保持考直接题和推论题，旧值计直接、推论和改写三种题型。

| 种子 | 轨道 | 1 轮 | 5 轮 | 25 轮 | 50 轮 | 改写 | 控制保持 | 同人串扰 | 首改保持 | 旧值回潮 |
|---:|:---:|---|---|---|---|---|---|---|---|---|
| 42 | A | 1/1/1 | 4/5/5 | 22/24/24 | 47/49/48 | 47/50 · 47/50 | 136/136 · 135/135 | 0/42 · 0/41 | 2/2 · 2/2 | 0/150 · 0/150 |
| 42 | B | 1/1/1 | 4/5/5 | 23/24/23 | 48/49/47 | 47/50 · 46/50 | 136/136 · 135/135 | 0/42 · 0/41 | 2/2 · 2/2 | 2/150 · 2/150 |
| 43 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 49/50 | 133/136 · 134/136 | 2/42 · 1/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 43 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 49/50 | 133/136 · 134/136 | 2/42 · 1/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 44 | A | 1/1/1 | 5/5/5 | 25/25/25 | 49/49/49 | 48/50 · 47/50 | 138/138 · 136/136 | 0/44 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 44 | B | 1/1/1 | 5/5/5 | 24/24/24 | 48/48/48 | 47/50 · 46/50 | 138/138 · 136/136 | 0/44 · 0/42 | 2/2 · 2/2 | 4/150 · 4/150 |
| 45 | A | 1/1/1 | 5/5/5 | 24/23/23 | 49/48/48 | 48/50 · 48/50 | 135/135 · 135/135 | 0/42 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 45 | B | 1/1/1 | 5/5/5 | 24/23/23 | 49/48/48 | 48/50 · 48/50 | 135/135 · 135/135 | 0/42 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 46 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 49/50 · 48/50 | 138/138 · 138/138 | 0/44 · 0/44 | 2/2 · 2/2 | 0/150 · 0/150 |
| 46 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 49/50 · 48/50 | 138/138 · 138/138 | 0/44 · 0/44 | 2/2 · 2/2 | 0/150 · 0/150 |
| 47 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 50/50 | 137/137 · 137/137 | 0/43 · 0/43 | 2/2 · 2/2 | 0/150 · 0/150 |
| 47 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 50/50 | 137/137 · 137/137 | 0/43 · 0/43 | 2/2 · 2/2 | 0/150 · 0/150 |

另起一组同一条规则连续改口三次的实验，六个种子的两条轨道每次冷启动都答对了最新版本。每轨各题型均为 18/18，显式和省略两种问法的旧值回潮各为 0/54。将局部逆矩阵换为单位阵后，六个种子第 50 轮的 A 轨成绩相同，本轮没有测出预条件带来的收益。

B 轨的单题护栏拦下种子 42 第 18 轮和种子 44 第 15、49 轮。被拒绝的修改仍计入分母。种子 43 第 46 轮最坏单题损失增加 0.177，低于 0.25 阈值，漏过一次串扰。两轨最终都未达到零遗忘。

下表仅计 d=2560、角色秩 16、短语宽度 5 的短语转移。每次读取指单个 Token 的一个路由步，包含候选键探测。整模的基础路由和索引刷新另计。

| 短语配置 | 常驻参数 | 每步激活 | FP32 逆矩阵 |
|---|---:|---:|---:|
| 旧稠密，理论值 | 524,288,000 | 524,288,000 | 6.25 GiB |
| 1,024 单元，秩 16，K=4，实测 | 212,074,496 | 1,123,328 | 1 MiB |
| 10,240 单元，秩 128，K=4，投影 | 16,965,959,680 | 6,922,240 | 640 MiB |

在 1,024 单元的近似检索中，给已知方向加扰后，有 96/96 次将真正的最近单元选进前四。随机新方向仅 31/96 次。迁移实验使用单页精确检索，432 条原子前提各占一个权重方向。将训练好的模型扩至两页并量化新页后，六个种子的推论命中数保持不变，种子 47 的直接题在扩页时从 72/72 降至 71/72。大规模稀疏召回和知识压缩仍待解决。

同一份起始权重也参加了完整 WikiText-103 验证集评测。含路由键的平均激活参数差异小于 0.8%。**三个种子的 PPL 都高于等激活预算的静态模型。**

| 种子 | 静态 PPL | 联合 PPL | 变化 |
|---|---:|---:|---:|
| 42 | 43.0743 | 48.1832 | +11.86% |
| 43 | 43.7924 | 49.3199 | +12.62% |
| 44 | 44.0336 | 48.6339 | +10.45% |

指定的 RTX 3080 Ti 服务器上全量测试通过 93 项，另有 1 条 Starlette 测试客户端弃用警告。

[架构图、分阶段数据、消融及复现命令](ARCHITECTURE.md#10-paged-phrase-transitions)

## 多关系、多 Token 与反复纠错 · multi_rel_v3

以下保留 Sprint 3 的历史测量。现在所有校准命令均排除留出人物的原子问题，旧参数 `--precondition all` 也只使用训练族。

这是当前默认迁移协议。v2 字节 BPE 把每个人名、属性和答案编码成 2 至 3 个 Token。每人同时绑定证件、团队、班次，分别推导入口、楼层、主管。48 名训练人物有组合题，24 名留出人物只学原子前提。训练时反复重排训练族的两段关系，以自回归和多 Token 预测交叉熵学习如何连接它们。词嵌入始终可训练，训练不使用跳数标签，也没有按答案等价分组的预训练。

~~~bash
python -B scripts/bench_transfer.py --protocol multi_rel_v3 --device cuda --seed 42 --edits 50 --track both --out-dir work/final/42
python -B scripts/bench_transfer.py --device cuda --seed 42 --edits 50 --track both --precondition --reuse-fit work/final/42 --skip-service --out-dir work/metric/42
python -B -m scripts.writer_eval --device cuda --source work/final/42 --out-dir work/gates/42
~~~

上下文路由保留完整序列算子和残差流。模型结合短语内容和关系构造地址，通过共享转移矩阵生成多个连续向量，供下一步直接读取。模型在固定计算预算内学习每步读出的权重，中间状态无需投影到单个词表 ID。局部修正只更新共享矩阵，整条短语连同结束符在本实验中只需一次秩一更新。每轮清空全部可写行，再由独立 CPU 子进程冷加载并贪心生成。本次 50 轮实验中，A 不使用保留样本，B 仅用另外 143 条已学原子前提验收。

种子 42 至 46 在修改前的推论、改写各答对 360/360。切断中间反馈后，直接题仍为 360/360，推论降至 0/360。同一条规则连续改口三次，每条轨道的直接、推论、改写共 45/45 命中最新值，历史旧值回潮 0/45。下表是从相同初始权重另起的不同规则连续修改实验。串扰统计同一人物其他未改关系中原本答对、后来答错的推论和改写。

| 更新方式 | 轨道 | 轮次 | 直接 | 推论 | 改写 | 命中旧值 | 未改题保持 | 同人串扰 | 首条直接与推论均存活 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 普通 | A | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| 普通 | A | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1360/1365 | 0/100 | 5/5 |
| 普通 | A | 25 | 117/125 | 120/125 | 120/125 | 0/375 | 1044/1065 | 14/470 | 4/5 |
| 普通 | A | 50 | 209/250 | 207/250 | 206/250 | 9/750 | 671/690 | 14/220 | 3/5 |
| 普通 | B | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| 普通 | B | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1360/1365 | 0/100 | 5/5 |
| 普通 | B | 25 | 117/125 | 120/125 | 120/125 | 0/375 | 1044/1065 | 14/470 | 4/5 |
| 普通 | B | 50 | 209/250 | 207/250 | 206/250 | 9/750 | 671/690 | 14/220 | 3/5 |
| 预条件 | A | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| 预条件 | A | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1365/1365 | 0/100 | 5/5 |
| 预条件 | A | 25 | 125/125 | 125/125 | 125/125 | 0/375 | 1065/1065 | 0/470 | 5/5 |
| 预条件 | A | 50 | 250/250 | 250/250 | 250/250 | 0/750 | 690/690 | 0/220 | 5/5 |
| 预条件 | B | 1 | 5/5 | 5/5 | 5/5 | 0/15 | 1425/1425 | 0/20 | 5/5 |
| 预条件 | B | 5 | 25/25 | 25/25 | 25/25 | 0/75 | 1365/1365 | 0/100 | 5/5 |
| 预条件 | B | 25 | 125/125 | 125/125 | 125/125 | 0/375 | 1065/1065 | 0/470 | 5/5 |
| 预条件 | B | 50 | 250/250 | 250/250 | 250/250 | 0/750 | 690/690 | 0/220 | 5/5 |

普通最小范数更新无需额外统计。当时的预条件版本在修改开始前用 432 个问题估计一次路由地址二阶矩，包含留出人物的原子问题。离线优化器多用 16 MiB，推理权重不携带这张矩阵。只用平均损失验收未能拦住累积错误。[架构文档](ARCHITECTURE.md#8-multi-relation-transfer)列出了逐种子数据、消融及训练课程的限制。

额外的 `--precondition disjoint` 对照只用训练人物的 288 个原子问题估计二阶统计。第 50 轮，A 轨推论答对 244/250，未改题保持 682/690，同人串扰 6/220，首条存活 5/5。校准问题的覆盖范围会影响保持率。

**主实验的问句会点出中间关系。** 去掉“通过他的工牌”这类提示，改前推论降至 4/360。用全部原子问题校准的 A 轨在第 50 轮只答对 0/250 道省略提示的推论，改写为 26/250。只用 48 名训练人物再练 96 步后，两项分别升至 244/250 和 209/250，原问法则降至 246/250 和 245/250。[附加实验](ARCHITECTURE.md#questions-without-the-intermediate-relation)单独报告了这组结果。

另测上一版出错的种子 47，改前推论为 68/72，连改五条后普通规则为 3/5，预条件版本为 4/5。首条修改的推论第二步与直接题的地址余弦只有 0.0554，第二步权重很高，答案仍未跟上修改。表中保留原定五种子。45、46 只在主实验开发时作为盲种子。

新建模型时可用 `scripts/train_srg.py --contextual-routing --span-interaction 1.5` 开启短语交互，`--gated-context` 让模型学习残差混合系数。加 `--write-context-gate` 可启用整句写入门。元训练样本的 `category` 用于均衡采样，`should_write` 提供写入标签。`--gate-weight` 控制门监督强度，`--writer-only` 只训练写入头。单独元训练时沿用原 checkpoint 的架构。

两种写入头各完成 100 步元训练，服务端均未强制开启。原写入头和新增上下文门分别触发纠错 48/60、51/60，陈述 45/60、42/60，假设句误写 20/60、9/60，闲聊均为 0/60。写入后马上追问，两者都是 0/60。每种子另行确认一条纠错并落盘，两个版本冷启动后均答对 15/15，未改题保持 1,425/1,425。该版本的持久学习需要已确认的纠错答案。

[WikiText-103 留出验证](ARCHITECTURE.md#9-wikitext-103-paired-language-modeling)的平均子词 PPL 依次为静态主干 21.51428、上下文路由 22.45152、加入短语交互 22.47630、再让模型学习残差混合系数 21.26208。最后一组的种子 44 仍退化 0.01858。各组独立训练 358,400 个 Token，窗口长 128，上下文版参数更多。该实验分别训练了两份权重。Sprint 4 已在单一权重上联合验证，多卡训练仍待验证。

## 两跳组合盲测 · compositional_v2

~~~bash
for seed in 42 43 44; do
  python -B scripts/bench_transfer.py --protocol compositional_v2 --variant baseline --seed "$seed" --device cpu
  python -B scripts/bench_transfer.py --protocol compositional_v2 --edits 25 --track both --device cuda --seed "$seed" --update-rule both
done
~~~

v2 协议使用 48 组独立训练实体和 35 组留出实体。训练组学习原子关系和组合题。留出组只学习原子关系。改写问法的完整句型在两组训练数据中均未出现。训练显式监督路由深度，纠错只提供一条“证 → 新门”。两种留出问法改前各达到 80% 才执行修改。

- `--edits 1|5|25` 使用相同序列的前缀。最多可设为 100，留出规模会随需要增加，始终保留至少 10 组对照。每轮清零可写行，独立 CPU 子进程只收到便携权重和问题，贪心生成最多 10 个 Token，按整串完全匹配计分。
- A 不传保留样本。B 只在更新前后验收其余已学原子前提，包括此前已通过的修改。两条轨道共用同一初始权重。默认 `--update-rule local` 对命中的锁定单元做最小范数的秩一修正。`both` 额外从同一初始权重运行 CPU 上的旧 SSE 更新器。
- 每个实验的 `report.json` 保存全部预测、逐轮指标、更新报告和关键轮次的路由轨迹与消融。对照保持率只统计改前答对且尚未修改的直接、推论与改写题。旧答案命中统计这三类已修改题。末列表示首条修改的直接和推论同时答对的种子数。

在 RTX 3080 Ti 上训练和纠错，PyTorch 2.13.0+cu132，种子 42、43、44。原架构改前推论和改写在 CPU 上为 1/105、0/105，在 GPU 上为 1/105、1/105，均未通过门禁。GPU 基线中有 100 组能单独答对两条前提，这些组的推论和改写仍各只有 1/100。启用对齐路由并配合分阶段训练后，两项均为 105/105。现有预设默认关闭对齐路由。

| 轨道 | 轮次 | 验收通过 | 直接 | 推论 | 改写 | 命中旧答案 | 对照保持 | 首条两题均对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 3/3 | 3/3 | 3/3 | 3/3 | 0/9 | 306/306 | 3/3 |
| A | 5 | 15/15 | 15/15 | 15/15 | 15/15 | 0/45 | 270/270 | 3/3 |
| A | 25 | 75/75 | 75/75 | 75/75 | 75/75 | 0/225 | 90/90 | 3/3 |
| B | 1 | 3/3 | 3/3 | 3/3 | 3/3 | 0/9 | 306/306 | 3/3 |
| B | 5 | 15/15 | 15/15 | 15/15 | 15/15 | 0/45 | 270/270 | 3/3 |
| B | 25 | 75/75 | 75/75 | 75/75 | 75/75 | 0/225 | 90/90 | 3/3 |

第 25 轮，旧 SSE 方案在 A、B 上的推论分别为 1/75、27/75，对照保持为 2/90、75/90。局部修正在两轨上成绩相同，B 未触发拒绝。只切断中间传递时，改前直接题仍为 105/105，推论降至 1/105。

另用相同的改前权重在 CPU 上运行两种更新规则。局部修正的 150 轮逐题结果与 GPU 一致。三种子分别独立重训 1 次和 5 次修改的实验，逐题答案与 25 次长跑的相应轮次一致。种子 42 的 5 次重训中，每轨有 3 轮命中的单元集合发生变化。

这项实验限于单 Token 实体、固定两跳、每个输入只有一个后继的合成任务。训练用过独立实体的组合示例，留出实体没有组合监督。追加的种子 45、46、47 在第 5 轮两条轨道的推论各为 5/5、5/5、4/5。种子 47 有一题输出了中间属性。自然对话中的多词实体、多关系和长期迁移仍需另测。详见[逐种子结果与消融](ARCHITECTURE.md#6-compositional_v2)。

## 历史对照 · premises_only_v1

```bash
python scripts/bench_transfer.py --protocol premises_only_v1 --mode single-edit --seed 42
python scripts/bench_transfer.py --protocol premises_only_v1 --mode multi-edit --seed 42
```

脚本随机分配十组人名、通行证和出口。预训练只教“人持有什么证”和“证走哪个门”。每次纠错只监督一条通行证规则，更新器拿不到人物对应的出口题、留出反馈或重试机会。实验评估有监督离线纠错之后的零直接监督推论，未使用在线写入头。

修改前和所有修改完成后，各复制一份模型并清零剩余可写槽的全部参数。两个独立进程只加载导出权重，关闭写入，贪心生成最多 10 个 Token。按解码结果完全相等计分。`work/transfer/<模式>-42/report.json` 包含训练前提、每次更新结果、全部原始回答和各项分母。

首轮使用 CPU、PyTorch 2.15.0+cpu、单线程、种子 42。模型采用 `tiny`、4 个路由步，预训练 180 步，每轮离线纠错最多 60 步。

| 模式 | 更新通过 | 直接题 | 跨事实推论 | 推论改写 | 命中旧答案 | 无关组原答对题保持 |
|---|---:|---:|---:|---:|---:|---:|
| 单次修改 | 1/1 | 1/1 | 1/1 | 1/1 | 0/3 | 8/9 |
| 顺序修改五次 | 5/5 | 3/5 | 0/5 | 0/5 | 4/15 | 1/5 |

修改前，十个人证绑定和十条出口规则全部答对，两种人物推论各 0/10。单次修改后，多名无关人物也被分配到了同一个新出口。五次修改后，人证绑定降至 8/10。现有结果没有证明稳定的跨事实迁移。

“命中旧答案”统计三种问法中恢复旧出口标签的次数，无法单独证明此前曾经答对新出口。无关组保持率只统计原本答对的题，首次运行中这些题全部是直接题。若计入无关组全部问法，两种模式分别为 8/27、1/15。没有原本答对的题时，保持率记为 `null`。

再用相同配置运行种子 43 和 44，按题数合并三个种子。两种模式在同一种子下共用初始训练条件和第一次编辑，因此分别统计。

| 模式 | 更新通过 | 直接题 | 跨事实推论 | 推论改写 | 命中旧答案 | 无关组原答对题保持 |
|---|---:|---:|---:|---:|---:|---:|
| 单次修改 | 3/3 | 3/3 | 2/3 | 1/3 | 0/9 | 24/25 |
| 顺序修改五次 | 15/15 | 11/15 | 0/15 | 1/15 | 6/45 | 9/13 |

连续修改组在修改前的人物推论也只答对 1/15。新版协议将改前能力和修改后的迁移分开计分。

## WikiText-103 四模型对比

默认脚本使用内置小样本做冒烟测试。`--text-file` 按原顺序预留末尾约 10% 的行做验证。Parquet 模式读取独立文件中的 `text` 列。准备 Salesforce WikiText-103 raw v1 数据，参考版本为 `b08601e04326c79dfdd32d625aee71d232d685c3`。在仓库根目录放好下列分片即可运行最后一条命令。

```bash
python -m pip install pyarrow
python scripts/bench_three_arm.py --steps 3 --include-sse-growth
python scripts/bench_three_arm.py --text-file corpus.txt --include-sse-growth
python scripts/bench_three_arm.py --train-parquet wikitext-103-raw-v1/train-00000-of-00002.parquet wikitext-103-raw-v1/train-00001-of-00002.parquet --val-parquet wikitext-103-raw-v1/validation-00000-of-00001.parquet --preset small --steps 600 --batch-size 8 --seq-len 256 --lr 0.0005 --seed 42 --include-sse-growth --output work/wiki103.json
```

四组共享仅从训练集学习的分词器、相同的采样窗口、文档边界和按有效 Token 加权的留出集评测。扩容组在第 200 和 400 步尝试扩容。`--train-rows`、`--tokenizer-rows` 和 `--val-batches` 控制读取范围。默认评测全部验证数据。

报告输出 CE、PPL、每步耗时、吞吐、扩容记录和首个验证窗口中逐 Token 去重后的激活参数。FLOPs 使用最终布局额外执行一次前向和反向，按 PyTorch 支持计数的算子和实际张量形状统计，未覆盖全部硬件指令。步耗时排除扩容、计数和验证。四组训练 Token 预算相同，计算成本可能不同。

## 离线更新与扩容

- `OfflineUpdater.update` 的 `retention_train_pairs` 只参与训练保护损失，`retention_val_pairs` 只参与验收。旧参数 `retention_pairs` 仅作为验收集别名。相同问题不能同时出现在训练集和验收集。
- 纠错损失必须下降超过 `min_correction_improvement`，默认值为 0。剩余可写槽静音和恢复后的两种状态都要通过纠错及留出验收。拒绝时恢复完整快照，异常时恢复后重新抛出。
- `max_pages` 限制扩容和晋升补位。达到上限后先尝试回收符合条件的低使用率单元，仍不足时明确告警并截断。预设页数是上限，实际增长取决于可分裂单元。
- `parameter_report()["active_unique_params"]` 是默认步数和 Top-K 下的配置上界。`measured_active_params` 沿实际路径逐 Token 去重，返回均值和峰值，另列全池路由打分成本。固定 Top-K 时，评分和阻尼张量仍随池容量增长。

## 模型结构

```mermaid
flowchart TD
    In["输入 Token 序列 → tok_emb & routing_init"] --> LoopStart

    subgraph GraphLoop["无层叠自主路由循环 (s = 0 .. n_steps_active - 1)"]
        LoopStart["隐藏态 x 与球面路由态 r"] --> SeqOps["SequenceOpPool: LatentAttnOp + DeltaRecurrentOp"]
        LoopStart --> KVBus["SharedLatentKV 潜态投影总线 (d_kv_latent)"]
        KVBus --> SeqOps
        LoopStart --> ResCore["ResidualCore (共享 SwiGLU)"]
        SeqOps --> UnitNorm["unit_in_norm (x + dx_seq / sqrt(S))"]
        UnitNorm --> UnitPool["PagedUnitPool: 1/2 桶分组 BMM + Top-K 锁定单元 + top_k_writable 保底配额"]
        SeqOps --> DualUpdate["双轨更新: x 残差缩放累加 & r 球面动量转移 (E_i h_i + 耦合 Revisit Damping)"]
        UnitPool --> DualUpdate
        ResCore --> DualUpdate
        DualUpdate -->|"动态路由步进 (训练时可选随机步数)"| LoopStart
    end

    DualUpdate --> Head["final_norm → LM Head Logits (无对话历史输出)"]

    In -.->|"仅用户发言, 绝不回流模型回复"| WriteHead["OnlineSlotWriteHead (尾端乘法条件 + 背景吸收槽 m=0)"]
    WriteHead -.->|"启用后原地单步 Delta 更新 (V_i, E_i, k_i)"| UnitPool

    UnitPool -.->|"高方差父单元非零克隆 + Paired Exclusion"| SSE["Subspace Split Expansion (SSE) & Page INT8 Freeze"]
    SSE -.->|"页数受限，Top-K 预算固定"| UnitPool

    UnitPool -.->|"定向 SSE + 0 梯度掩码 + promote_slots"| Updater["OfflineUpdater + RetentionGuard 原子回滚"]
    Updater -.->|"保留集退化超阈值则逐位逐页回滚"| UnitPool
```

### 序列和计算单元

[计算池](adhara_core/unit_pool.py)按 `UnitPage` 存放计算单元。每个单元持有球面路由键 $k_i$ 与四个参数矩阵 $(U_i, G_i, V_i, E_i)$。归一化激活 $h_{t,i}$ 产生内容残差增量 $V_i h_{t,i}$ 和路由增量 $E_i h_{t,i}$。后者与序列算子的 `transition_proj` 共同决定下一步路由。

$$r_t^{(s+1)} = \operatorname{Norm}\!\Big(\alpha_r r_t^{(s)} + \Delta r_{t,\text{seq}}^{(s)} + \sum_{i \in \mathcal{A}_t^{(s)}} g_{t,i}^{(s)} E_i h_{t,i}^{(s)}\Big)$$

每步共享潜空间 KV，并从因果注意力和 Gated DeltaNet 中选路。计算单元使用分组矩阵乘法，每步给可写槽预留席位。消融开关 `ablate_transitions` 同时关闭序列算子和计算单元的转移输出。

### 预设与历史数据

| 预设 | 宽度 | 路由步数 | 初始页数 → 页数上限 | 预设词表下的参数规模 | 标称激活上界 |
|---|---:|---:|---:|---:|---:|
| tiny | 128 | 6 | 2 → 6 | 0.83M → 1.68M | 0.72M |
| small | 256 | 10 | 3 → 9 | 18.91M → 49.06M | 6.97M |
| verify_0.1b | 512 | 16 | 3 → 11 | 102.58M → 312.56M | 50.09M |
| assistant_1.5b_128k | 1024 | 16 | 14 → 32 | 1.53B → 3.40B | 0.49B |
| scale_10b | 2560 | 24 | 10 → 16 | 11.01B → 17.15B | 2.31B |

`assistant_1.5b_128k`（128K 上下文、4096 滑窗 + 128 分块摘要、6 Delta + 2 Attn 混合算子）与 `scale_10b` 为配置估算。训练命令采用实际学到的词表大小。文本入口会把整个 Token 流放进内存。大规模训练可使用 `--shards` 分片读取和 `torchrun` 分布式预训练。

[架构文档](ARCHITECTURE.md) 保留了早期 RTX 3080 Ti 的实验记录。WikiText-103 历史 PPL 依次为 Dense 130.12、分层 MoE 133.64、静态 SRG 86.18、扩容 SRG 90.44。原扩容实验早于优化器动量保留改动。历史四模型配置只复测了训练集与验证集各前 100 行的 3 步运行，600 步结果待复测。旧版纠错实验与本页的推论盲测采用不同协议。

### 核心模块与文档导航

| 文件 | 说明 |
| --- | --- |
| [README.md](README.md) | 英文主文档 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 架构总览、模块映射与实测摘要 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 贡献规范、纯 PyTorch 零作弊红线与提交清单 |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`、结构特殊 Token 与预设规模（`tiny` / `small` / `verify_0.1b` / `assistant_1.5b_128k` / `scale_10b`） |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `SequenceOpPool`、`LatentAttnOp`（3D M-RoPE + `SharedLatentKV`）、`DeltaRecurrentOp`（WY Gated DeltaNet） |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `PagedUnitPool`、`UnitPage`、1/2 桶分组 BMM、向量化 `Paired Exclusion`、`split_expand` / `grow_page`、`freeze_page_int8`、双态槽位操作 |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`、`ResidualCore`、`OnlineSlotWriteHead`、`halt_head`、延迟检查点统计、零历史生成与便携权重 I/O（`adhara_srg_v3`/`v4`） |
| [adhara_core/duplex.py](adhara_core/duplex.py) | 文本全双工 `DuplexBridge`、`DuplexSession`、`SentenceChunkedTextSink`（打断停播）、`train_duplex`，以及预留语音接口（`AudioCodebookBridge`、`DuplexModalityCodec`） |
| [adhara_core/bifurcation.py](adhara_core/bifurcation.py) | 扁平局部技能分叉子单元表（`BifurcationChildren`）与血统合法性校验 |
| [adhara_core/skill_location.py](adhara_core/skill_location.py)、[skill_training.py](adhara_core/skill_training.py) 与 [skill_eval.py](adhara_core/skill_eval.py) | 局部分叉技能定位、低秩/局部行隔离训练与冷启子进程验收 |
| [adhara_core/contextual.py](adhara_core/contextual.py) | 连续短语预测、关系条件化地址与因果读出 |
| [adhara_core/updater.py](adhara_core/updater.py) | `OfflineUpdater`、`UpdateReport`、低秩短语更新、定向 SSE、两次验收与原子回滚 |
| [adhara_core/training_state.py](adhara_core/training_state.py) 和 [streaming.py](adhara_core/streaming.py) | DDP / FSDP（`fsdp_zero2`、`fsdp_zero3`）同步、预训练状态和分片读取 |
| [adhara_core/trainer.py](adhara_core/trainer.py) | `train_with_expansion`、`train_sft`（`<MEM>` 掩码、WSD、FSDP、`halt_loss_weight`）、`sync_optimizer_after_expansion`、`train_episodic_correction_meta` |
| [adhara_core/replay.py](adhara_core/replay.py) | 研究专用训练误差重放内存（已由 `tests/test_gwt_research_isolation.py` 与默认训练隔离） |
| [adhara_core/audit.py](adhara_core/audit.py) | `anatomy_report`、`transition_ablation_report`、`topology_report`、`cold_subprocess_eval` |
| [adhara_core/baselines.py](adhara_core/baselines.py) | 同 Token 预算对照组 `BaselineDenseTransformer` 与 `BaselineLayeredMoE` |
| [adhara_core/tokenizer.py](adhara_core/tokenizer.py) 与 [adhara_core/corpus.py](adhara_core/corpus.py) | 零正则字节级 `ByteBPETokenizer` 与打包语料加载器 |
| [adhara_core/serve.py](adhara_core/serve.py) | 单轮推理、文本全双工 HTTP/WS 接口（`/v1/duplex/tick`、`/ws/duplex`）、确认反馈、后台更新和原子发布 |
| [adhara_core/device_utils.py](adhara_core/device_utils.py) 与 [adhara_core/numerics.py](adhara_core/numerics.py) | 计算后端抽象（CUDA/CPU/NPU）、自动混合精度、AdamW 辅助与数值工具 |
| [adhara_em/](adhara_em/) 与 [adhara_em/backbones/](adhara_em/backbones/) | 开源嫁接 `Adhara-EM`：`EMConfig`、`SharedPagedMemoryBank`（双门写入与混合词法重排）、`EMOnlineWriteHead`、`ResidualBifurcationAdapter`、`AdharaEMGraft` 及模块化基座插件（`BackboneAdapter`、`Qwen4MoeBackboneAdapter`） |
| [config/corpus_roles.json](config/corpus_roles.json) 与 [config/em_presets/](config/em_presets/) | 多语种语料角色标记与 `Adhara-EM` JSON 预设（`35b_a3b_qwen4.json`、`4b_qwen3_1k_mem.json`、`4b_qwen35_1k_mem.json`） |
| [scripts/train_srg.py](scripts/train_srg.py) 与 [scripts/run_0.1b_to_0.3b.sh](scripts/run_0.1b_to_0.3b.sh) | 原生 SRG 预训练、SFT、元写入与全双工训练入口 |
| [scripts/train_adhara_em.py](scripts/train_adhara_em.py) 与 [scripts/gen_em_data.py](scripts/gen_em_data.py) | `Adhara-EM` 审计、路由/写入/技能进化训练、评测与双语数据生成 |
| [scripts/bench_skill_learning.py](scripts/bench_skill_learning.py) 和 [bench_collisions.py](scripts/bench_collisions.py) | 新规则泛化与高密度连续编辑 |
| [scripts/bench_training.py](scripts/bench_training.py) 和 [summarize_joint.py](scripts/summarize_joint.py) | 吞吐测量与同权重验收 |
| [scripts/verify_audit.py](scripts/verify_audit.py) | 路由轨迹与激活参数审计 |
| [scripts/bench_transfer.py](scripts/bench_transfer.py) | 迁移协议选择与前提修改盲测 |
| [scripts/bench_three_arm.py](scripts/bench_three_arm.py) | 留出集三模型对比与可选动态扩容组 |
| [scripts/multi_rel.py](scripts/multi_rel.py) · [scripts/writer_eval.py](scripts/writer_eval.py) | 多关系训练、反复纠错与服务端实测 |
| [scripts/probe_transition.py](scripts/probe_transition.py) | 冷启动中间向量替换与序列算子消融 |
| [scripts/bench_implicit.py](scripts/bench_implicit.py) | 省略中间关系的问法与训练人物补充训练对照 |
| [docs/gwt_reuse_research.md](docs/gwt_reuse_research.md) | GWT/Eden 复用试验隔离记录（1–4 轮，不进入默认训练） |
| [tests/](tests/) | 回归测试与防火墙（`test_source_policy.py`、`test_srg_core.py`、`test_srg_duplex.py`、`test_adhara_em.py`、`test_sft_fsdp_halt.py`、`test_sprint6a.py`、`test_gwt_research_isolation.py` 等） |
| [LICENSE](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff) | 官方 Apache-2.0 开源协议、强制归属声明与学术引用元数据 |

---

## 开源协议、归属与学术引用

- **开源协议**：本项目采用官方标准 [Apache License 2.0](LICENSE)。依据协议第 4 条，任何二次分发或衍生作品必须附带协议副本、在修改文件中显著标注改动，并完整保留 [NOTICE](NOTICE) 中的版权与归属声明。
- **学术规范与现有技术说明**：非常欢迎高校与研究团队直接复现或作为基线对比。请遵循学术诚信与 [CITATION.cff](CITATION.cff) 规范明确标注出处与原论文，严禁抹除版权/归属声明或将已公开架构冒充原创成果。本仓库全部公开提交记录、Release 标签及配套预印本均构成具公开时间戳的全球现有技术（Prior Art）。
