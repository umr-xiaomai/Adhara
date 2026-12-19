# Adhara（弧矢七）— 零预训练自生长活体神经大脑

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b> | <a href="ARCHITECTURE.md">架构文档</a> | <a href="docs/ADHARA_FRONTIER_ROADMAP.md">前沿演进路线图</a> | <a href="MODEL_CARD.md">Model Card</a> | <a href="CONTRIBUTING.md">参与贡献</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://github.com/umr-xiaomai/Adhara/releases"><img src="https://img.shields.io/badge/Release-Adhara%202.5%20(v2.5)-6f42c1.svg" alt="Release Adhara 2.5"></a>
  <a href="https://huggingface.co/hoilai-ltd/Adhara2-0.3B"><img src="https://img.shields.io/badge/Hugging%20Face-Adhara2--0.3B-FFD21E.svg" alt="Hugging Face Adhara2-0.3B"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B%20%7C%20CUDA%20%7C%20Ascend%20NPU-EE4C2C.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Pretrained%20LLM-0%25%20From%20Scratch-2ea44f.svg" alt="Zero Pretrained LLM">
  <img src="https://img.shields.io/badge/Tests-153%20Passed-brightgreen.svg" alt="Tests">
</p>

> **训练结束，生长开始（When Training Ends, Growth Begins）。**
> **Adhara（弧矢七）** 是 **HoiLai（[`hoilai-ltd`](https://huggingface.co/hoilai-ltd)）** 推出的**零预训练基座、显存动态权重可生长、可在持续交互中自主修改参数并按需长出新脑区**的开源活体神经大脑（当前发布代际：**`Adhara 2.5` / `v2.5`**）。
>
> **版本与兼容性**：`main` 分支现已完整升级至 **`Adhara 2.5`（[`v2.5`](https://github.com/umr-xiaomai/Adhara/releases/tag/v2.5)）**，同时对已发布的 [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) 权重保持 **100% `strict=True` 向下兼容**；经典 **`Adhara 2`（[`v2`](https://github.com/umr-xiaomai/Adhara/releases/tag/v2)）** 永久保留在 [`release/adhara2`](https://github.com/umr-xiaomai/Adhara/tree/release/adhara2) 分支中。

> **在 HoiLai Adhara2 家族中的定位**
> - **`Adhara2-WSV`（已开源）**：[`Adhara2-WSV-Pulsar-12B`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Pulsar-12B)、[`Adhara2-WSV-Horizon-27B-Preview`](https://huggingface.co/hoilai-ltd/Adhara2-WSV-Horizon-27B-Preview) —— 面向物理世界状态视觉与具身感知支线；
> - **`Adhara2` Live Neural Brain（本仓库）**：**彻底不依赖任何外部预训练大模型**，从纯随机权重与自研字节级分词起步，让模型在日常聊天中通过 Titans 显存快权重实时改写记忆、在保护性睡眠中用你的反馈微调自身权重、并在冻结旧知识的前提下原地长出专属路由微专家——致力于打造普通本地显存即可养大的 `≤ 8B` 活体数字生命大脑。

---

## Adhara 2.5 (`v2.5`) 重磅架构升级

`Adhara2.5` 在保持 100% 纯原生 PyTorch、零外部大模型库的前提下，将 `Adhara2` 活体大脑全面进化为**$O(L)$ 线性长程混合骨架 + 原生深度潜空间推理 + 多轮工具交互 RLVR + 四维零遗忘自生长 + 跨代纯权重热插拔**架构：

1. **7:1 $O(L)$ 分块 Gated DeltaNet + Learned NSA++ 块稀疏 GQA + 稀疏 MoE**（[neural/linear_delta.py](neural/linear_delta.py)、[neural/sparse_modules.py](neural/sparse_modules.py)）：
   - 严格数学等价的 WY 分块递归 `GatedDeltaNetLayer`（支持 `<BOS>` 跨文档隔离与 $O(1)$ 流式推理状态 `live_S`），配合 **Context-Dropout** 迫使快权重主动激活；单张 RTX 3060 12GB（`adhara25_sandbox`, 121.2M）实测：**`128K` 上下文仅占 `2.27 GiB` 显存（`6.75s`）**、无原文 DeltaNet 覆写回忆 **`25% → 100%`**、`SemanticHead` 对比各向同性边际 **`0.0427 → 0.5735`（提升 `13.4×`）**。
   - 全局稀疏注意力层支持可学习显著性块压缩（`Learned NSA++`），FFN 支持 DeepSeek 风格 Shared + Top-K Routed `SparseMoESwiGLU`。
2. **原生深度潜空间推理核 + 多轮工具交互梦境 RLVR / GRPO**（[neural/sparse_modules.py](neural/sparse_modules.py)、[neural/rlvr.py](neural/rlvr.py)）：
   - **全块输入锚定因果 `LatentRecurrentCore`**：每步潜空间迭代包含原问题门控注入 + 严格因果 RoPE 跨词重扫 + SwiGLU 推演，支持 ACT 自适应停机、逐层步 KV 缓存与 **Test-Time Depth Scaling**（测试时任意拉长思考步数）。
   - **连续潜空间思维链（`ContinuousThoughtProjector`）+ 原生过程价值头（`ProcessValueHead`）**：支持 Coconut 风格无损连续 `<MEM>` 叠加态思考，并由 $V(h_t)\in(0,1)$ 驱动 `reason_with_search()` 进行 PRM 剪枝回溯。
   - **闭环梦境自我博弈引擎（`DreamingGRPOTrainer`）**：纯 PyTorch 无参考多轮 PPO-Clip GRPO + 熵正则 + 客观验证器（`ExactMathVerifier`、`SymbolicRuleVerifier`、隔离进程 `PythonUnitTestVerifier`）+ 多轮工具沙盒（`MathScratchpadToolEnv`、`PythonREPLToolEnv`）+ 5 级 ZPD `AdaptiveCurriculumProposer`（纯 0/1 客观奖励自我博弈实测 `25% → 100%` 贪心 / `96.88%` rollout）。
3. **事件驱动神经发生、Nyström Sketch-ONSP 与 6× 四维零遗忘发育生长**（[neural/neurogenic.py](neural/neurogenic.py)、[neural/growth.py](neural/growth.py)）：
   - **事件驱动三路可塑性 + 流式 `Sketch-ONSP`**：单遍流式低秩正交零空间投影（$O(N d r + d r^2)$，旧能力锚点漂移再降 `-21.4%`）+ 融合 3-GEMM 微专家调度 + 仅微专家增量快照回滚（内存开销降低 `>90%`）。
   - **四阶段零遗忘发育生长控制器（`DevelopmentalGrowthController`）**：支持 MoE 专家无损扩容（`grow_moe_experts` / `AdditiveMoEBank`）、加层（`grow_backbone_layers`）、加宽（`grow_d_model`）与 FFN 拓宽——实测 **`1.41M → 8.71M`（`6.16×` 参数生长）** 且 `save_soul/load_soul` 往返误差严格为 `0.0`。
4. **GICSB v2：跨代零文本纯张量灵魂总线**（[neural/soul_bus.py](neural/soul_bus.py)）：
   - 跨代不变规范神经总线（`.soulbus.pt`），采用冻结新代主干的双边 Read+Write ABI 对齐与 PCIe 追加式扩宽——零文本、零历史重放跨代热插拔实测：`4L d=128 → 6L d=192`（`0% → 87.5%`）、总线扩宽 `64D → 96D`（`0% → 100.0%`），目标代主干漂移严格 `0.0%`。
5. **三阶段训练 CLI 与原生 PyTorch `--fsdp`**（[neural/trainer.py](neural/trainer.py)）：
   - 统一 `python -m neural.trainer --stage pretrain | coconut | grpo` 入口，内置原生 `--fsdp` 分布式显存切分与 `--compile`，新增 `adhara25_tiny`、`adhara25_reasoner_tiny`、`adhara25_sandbox`、`adhara25_0.5b` 与 `adhara25_1.5b_moe` 预设。

---

## 核心能力架构

1. **100% 从零起步 + 零外挂 AST 防火墙**：原生 PyTorch 实现全部 GQA 混合注意力、RoPE/YaRN、Titans 活体快权重、UTF-8 字节级 `ByteBPE`（32,768 词表，0 `<UNK>`）与无参考 SimPO 对齐；[tests/test_neural_brain.py](tests/test_neural_brain.py) 通过 AST 静态扫描锁死零 `transformers` / `huggingface_hub` / `tiktoken` / `jieba` / `ollama` / `vllm` / `sqlite3` 依赖与零硬编码中文回复话术。
2. **显存动态快权重 + 无原文反事实回忆**：每层维护慢先验 `(W1_init, W2_init)` 与显存常驻快权重 `(live_W1, live_W2)`，流式写入 16K–128K+ 对话不截断；Stage 2 注入可导反事实回忆训练，使模型在**撤掉原文与历史记录**后依然能直接从权重回忆、抵抗干扰并接受现场更正。
3. **每用户证据账本 + 限预算自主实验台 + 64 探针保护性睡眠**：每用户独立持久化证据与知识缺口账本（精确契约 + 零外挂语义混合召回 + `as_of` 时间点快照与防歧义拒答）、可中断恢复的自主假设验证实验台，以及带 64 条双语回归探针的**保护性睡眠（`guarded_sleep`）**——任何旧能力退化 `> 0.05 nats` 即整包原子回滚。
4. **路由式微专家自生长 + 隐式负反馈个性化 SimPO 睡眠**：
   - `SwiGLUMicroExpert`：输出投影零初始化挂载于 `SwiGLU`，出生瞬间与原模型逐比特等价；支持冻结主干与既有专家（`train_experts_only=True`），在后天持续聊天中不断长出新参数且零灾难性遗忘。
   - 外置双语隐式负反馈规则（识别嫌啰嗦/说教/出戏/答非所问）+ 偏好对队列，在保护性睡眠中执行无参考 SimPO 偏好微调，让表达风格越聊越契合你。
5. **一人一脑多租户隔离 & 全硬件原生支持**：公共慢权重在线只读，每位用户独享快权重/生长脑区/16D 潜态/128K 记忆流与防投毒门禁；原生支持 **NVIDIA CUDA（含 Tesla P40 `sm_61` 自动 FP32）、华为昇腾 NPU（910A FP16 / 910B BF16 + HCCL DDP）与纯 CPU**。

---

## 开源权重与评测进度（Release Matrix）

本仓库源代码与官方权重统一采用 **[Apache-2.0](LICENSE)** 协议开源（可商用、可二次微调与自由分发）。完整规格与诚实局限性见 [MODEL_CARD.md](MODEL_CARD.md)。

| 模型版本 | 活体总参数 | 训练配置与状态 | `val_loss` | `eval_recall` 成对翻转率 | 发布平台 |
| --- | ---: | --- | ---: | ---: | --- |
| **`hoilai-ltd/Adhara2-0.3B`**（首个公开权重，含完整源码） | `363.37M`（20 层 GQA + Titans） | 中英双语逻辑与多轮对话（`47.5k` 步 / `3.11B` tok + 459 对 SimPO，2× 昇腾 910A） | `1.5316` (S1) / `1.5370` (S2) | `79.17%` (`hist`) · `66.67%` (`sleep`) | [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) · [HF Space 套件](deploy/hf_space/) |
| `Adhara2-1B`（下一档主力） | `1,058.86M`（24 层 7:1 GQA） | 10B+ tokens（A800/A100 80G 流水线已就绪） | — | — | 欢迎社区算力共创（见 [路线图](#六社区共创路线图迈向-8b-本地自生长活体大脑)） |

---

## 3 分钟快速上手（CPU / GPU 开箱即跑）

### 1. 安装依赖

```bash
git clone https://github.com/umr-xiaomai/Adhara.git
cd Adhara

# 纯 CPU 体验 / 开发测试（轻量极速）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# NVIDIA GPU 训练或推理（按实际驱动替换 CUDA 版本）
# pip install torch --index-url https://download.pytorch.org/whl/cu124
# pip install -r requirements-gpu.txt
```

### 2. 无需下载权重：直接体验活体记忆、微专家生长与保护性睡眠

```bash
python -B -m neural.serve \
  --soul-dir runs/adhara2-demo --preset tiny \
  --device cpu --host 127.0.0.1 --port 8766 \
  --openwebui-upstream "" --online-update-every 4
```

`--online-update-every 4` 适合个人实例。每 4 轮允许记忆的 `default` 对话触发一次微专家训练，普通对话只用用户输入做下一词预测。机主确认回答、纠错或通过 `/api/learning/teach` 教授新答案时立即尝试学习。有效教学和确认也计入扩容间隔，连续教学可以独立触发多次扩容。两次扩容至少相隔 3 次有效交互，每层最多自动增长到 32 个微专家。

开启上述在线更新后，明确纠错或教学时，模型可根据正确答案的梯度，从最后两层中选择一层，更新原有前馈网络的输出权重。添加 `--online-experts-only` 可在自动学习时冻结全部原有主干权重。快速在线更新默认关闭。实例内所有用户共享更新后的权重，请为私人对话使用独立的 `--soul-dir`。

服务默认每 64 轮获准写入的机主对话尝试一次睡眠。没有可信回放可巩固时，模型可以从用户文本练习续写，或根据聊过的加减乘问题自动出题。练习只更新微专家，新题检查和旧题检查都通过后才保留。启用快速在线更新后，定时睡眠优先安排算术练习，跳过文本续写练习。用 `--no-sleep-practice` 关闭这两类练习和聊天纠错识别。预训练可添加 `--transfer-every 32 --transfer-weight 0.1` 练习从纠正后的示例推断规则。

训练同步执行，`auto_sleep` 中的 `backbone_updated`、`ffn_layer` 和 `added_params` 分别记录原有权重是否改变、候选层编号和净增参数。目标损失和新样本平均损失都要下降。旧题单次损失增幅或固定题相对初始慢权重的累计损失增幅超过 0.05 nats 时撤回更新。接受后立即保存。用 `python -m neural.eval_continual` 测试重载后的新题表现，参见[持续学习评测](spec/continual_learning.md)。

### 3. 直接运行已发布的 `Adhara2-0.3B` 权重

从 [`hoilai-ltd/Adhara2-0.3B`](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) 下载洁净 `BF16` 权重到 `souls/Adhara2-0.3B/` 后启动：

```bash
pip install -U huggingface_hub
hf download hoilai-ltd/Adhara2-0.3B \
  soul.pt config.json tokenizer.json meta.json sleep_anchors.jsonl \
  --local-dir souls/Adhara2-0.3B

# 自动选择 CUDA BF16 / Tesla P40 FP32 / Ascend NPU / CPU
python -m neural.serve \
  --soul-dir souls/Adhara2-0.3B \
  --host 0.0.0.0 --port 8766 \
  --device auto --dtype auto \
  --online-memory-steps 3 --auto-sleep-every 64 --auto-save-every 16 \
  --openwebui-upstream ""
```

启动后访问三大原生 Web 界面：
- **原生对话页**：`http://127.0.0.1:8766/chat`（逐字 SSE 流式、自主 `<think>` 折叠、临时无痕模式、强制记忆转译注入、👍/👎 现场教学、证据账本与实验台面板）
- **实时大脑可视化**：`http://127.0.0.1:8766/brain`（多层实时快权重范数、16D 潜态与生长脑区遥测）
- **总控与遥测面板**：`http://127.0.0.1:8766/`

---

## 目录结构

```text
Adhara/
├── neural/                 # 核心神经大脑、显存动态快权重、自生长微专家、训练、推理、评测与 Web UI
│   ├── config.py           #   模型预设（tiny..xl/1b & adhara25_*）、16D 无标签潜态、GQA/DeltaNet 配置与 KV 估算
│   ├── tokenizer.py        #   从零训练的 UTF-8 字节级 ByteBPE（32,768 词表，0 <UNK>）
│   ├── memory_layer.py     #   Titans 动态快权重、BOS 跨文档隔离、可导反事实写入、神经发生与修剪
│   ├── linear_delta.py     #   Adhara2.5 O(L) WY 分块 Gated DeltaNet、BOS 隔离与 O(1) 流式快权重状态
│   ├── sparse_modules.py   #   Learned NSA++ 块稀疏 GQA、稀疏 MoE、全块潜空间递归核、连续 <MEM> 与 PRM 价值头
│   ├── neurogenic.py       #   事件驱动三路可塑性、Nyström Sketch-ONSP 正交投影与微专家图谱融合/修剪
│   ├── soul_bus.py         #   GICSB v2 跨代不变规范神经总线（.soulbus.pt 零文本纯权重热插拔 ABI）
│   ├── rlvr.py             #   闭环梦境 GRPO/RLVR 引擎、客观验证器、多轮工具交互沙盒与 5 级 ZPD 课程器
│   ├── growth.py           #   四维零遗忘发育生长控制器（MoE 扩容 / 加层 / 加宽 / AdditiveMoEBank）
│   ├── model.py            #   AdharaNeuralBrain（Adhara2 + Adhara2.5 统一引擎，100% 兼容旧权重 strict=True）
│   ├── recall.py           #   反事实成对记忆回忆训练与因果打分
│   ├── eval_recall.py      #   四条件（空白/仅历史/仅记忆/混合）独立回忆对照评测 CLI
│   ├── evidence.py         #   每用户证据与缺口账本（精确契约 + 零外挂语义混合召回与防歧义拒答）
│   ├── learning_lab.py     #   限预算、可中断恢复的自主假设与独立场景复验实验台
│   ├── _lab_runtime.py     #   独立无外挂符号探究沙盒（switch/pattern）与反链规划器
│   ├── homeostasis.py      #   轻量生理稳态与气质状态机
│   ├── learning.py         #   学习循环、隐式不满识别与 /api/learning/*（含 /prefer、/grow_expert）
│   ├── sleep_replay.py     #   三层生物时间窗回放、偏好对队列与慢波/无参考 SimPO/仅微专家睡眠巩固
│   ├── sleep_guard.py      #   保护性睡眠（全量快照、64 探针双路径回归 + 偏好边际准入、自动回滚）
│   ├── eval_lifetime.py    #   6 阶段纯神经全生命周期对照诊断 CLI
│   ├── tenant_memory.py    #   公网多租户“一人一脑”三级隔离池 + 防投毒写入准入门禁
│   ├── memory_compiler.py  #   原生大白话 -> 多视角神经记忆轨迹转译器（零外部 LLM）
│   ├── device_utils.py     #   CUDA / 华为昇腾 NPU (CANN 8.0 单/多卡遥测) / Tesla P40 (FP32) / CPU 统一抽象
│   ├── trainer.py          #   单卡 / NCCL / HCCL DDP 训练器、流式 memmap、早停与反事实回忆辅助损失
│   ├── preference.py       #   无参考模型 SimPO/ORPO 逻辑与诚实偏好对齐（Stage 3）
│   ├── serve.py            #   常驻推理服务（/、/chat、/brain、REST、WebSocket、OpenAI /v1）
│   ├── monitor_app.py      #   训练期零显存占用实时大屏、大脑遥测与只读安全预览
│   ├── openai_compat.py    #   标准 OpenAI /v1 接口（单一自主思考模型 adhara + 后台任务防污染）
│   └── static/             #   监控台 monitor.html、大脑遥测 brain.html、原生对话 chat.html
├── docs/                   # 前沿演进路线图与后续升级备忘录（ADHARA_FRONTIER_ROADMAP.md）
├── scripts/                # 语料构建（含长程 NIAH/覆写语料）、A800/4090/昇腾流水线、Adhara2.5 基准评测与权重导出
├── config/                 # 原创种子语料、459 组偏好对、18 场景回忆题、64 睡眠探针、安全与隐式反馈规则
├── deploy/hf_space/        # Hugging Face Free CPU / Docker Space 一键部署套件
├── spec/                   # 无原文回忆与持续学习设计规格与独立验收文档
└── tests/                  # 全量自动化测试与 AST 防火墙（153 passed）
```

---

## 一、模型规格与资源估算

所有预设均在 [neural/config.py](neural/config.py) 中定义，采用 **16D 无标签连续潜态**。`mid` / `pro` / `1b` / `xl` 均原生内置 **GQA + 3:1 局部 4K 滑窗 / 全局 YaRN 混合注意力（`rope_theta=500000`）** 及**零遗忘层生长 / FFN 宽度生长 / 路由微专家生长 / 1M–2M 渐进上下文扩展**接口。

### 1. 模型预设与 KV-Cache 显存估算（BF16，代码实算）

| 预设 (`--preset`) | 层数分布（局部 4K / 全局） | `d_model` / `ffn` | 注意力头 (`H / KV`) | 初始慢权重 | 显存活快权重 | **活体总参数** | `128K` KV | **`1M` KV** | **`2M` KV** | 适用定位 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tiny` | `4`（`0 / 4`） | `128 / 320` | `4 / 4` | `1.50M` | `0.07M` | **`1.56M`** | `0.25 GB` | `2.00 GB` | `4.00 GB` | CPU 流程测试 / CI / 演示 |
| `mini` | `8`（`0 / 8`） | `512 / 1408` | `8 / 8` | `43.55M` | `2.10M` | **`45.65M`** | `2.00 GB` | `16.00 GB` | `32.00 GB` | 快速小规模消融验证 |
| `base` | `12`（`0 / 12`） | `768 / 2048` | `12 / 12` | `138.47M` | `7.08M` | **`145.55M`** | `4.50 GB` | `36.00 GB` | `72.00 GB` | 12G 显存轻量原型 |
| `mid` | `20`（`15 / 5`） | `1024 / 2880` | `16 / 4` (4:1) | `342.40M` | `20.97M` | **`363.37M`** | `0.68 GB` | `5.06 GB` | `10.06 GB` | **`Adhara2-0.3B`（4090 / 910A·910B 甜点档）** |
| `pro` | `20`（`15 / 5`） | `1536 / 4416` | `16 / 4` (4:1) | `682.90M` | `20.97M` | **`703.87M`** | `1.03 GB` | `7.59 GB` | `15.09 GB` | A800/A100 80G 满饱稳健档（~12.5B tok） |
| **`1b`（主力）** | **`24`（`18 / 6`）** | **`1792 / 5056`** | **`14 / 2` (7:1)** | **`1,033.69M`** | **`25.17M`** | **`1,058.86M`** | **`0.82 GB`** | **`6.07 GB`** | **`12.07 GB`** | **`Adhara2-1B` A800 80G 旗舰档（1M/2M 就绪）** |
| `xl` | `24`（`18 / 6`） | `2048 / 5888` | `16 / 4` (4:1) | `1,390.10M` | `39.32M` | **`1,429.43M`** | `1.64 GB` | `12.14 GB` | `24.14 GB` | 多卡 A800/A100 / Pro 6000 96G 合训 |

### 1.5 Adhara2.5 新增架构预设（$O(L)$ Gated DeltaNet + Learned NSA++ + 深度潜空间推理）

| 预设 (`--preset`) | 混合层分布（线性 DeltaNet / 块稀疏全局） | `d_model` | MoE / 深度推理组件 | 适用定位 |
| --- | --- | ---: | --- | --- |
| `adhara25_tiny` | `4L`（`3` DeltaNet / `1` 块稀疏 GQA） | `128` | 稠密 + `SemanticHead` | CPU 快速 CI 与机制验证 |
| `adhara25_reasoner_tiny` | `4L`（`3` DeltaNet / `1` 块稀疏 GQA） | `128` | 全块 `LatentRecurrentCore` + 连续 `<MEM>` + PRM | 深度潜空间推理与多轮 Agentic GRPO/RLVR CI |
| `adhara25_sandbox` | `12L`（`10` DeltaNet / `2` 块稀疏 GQA） | `768` | `121.2M` 稠密 + `SemanticHead` + Context-Dropout | 单张 RTX 3060 12GB 实测（`128K` 仅 `2.27 GiB` 显存） |
| **`adhara25_0.5b`** | **`24L`（`21` DeltaNet / `3` 块稀疏 GQA）** | **`1280`** | **稠密 + Learned NSA++ + 潜空间递归 + PRM + `<MEM>`** | **500M 稠密种子底座（原生 `32K → 128K+`）** |
| **`adhara25_1.5b_moe`** | **`24L`（`21` DeltaNet / `3` 块稀疏 GQA）** | **`1024`** | **Shared + `8×` Top-2 MoE（~1.5B 总参 / ~450M 激活）+ 全套深度推理** | **稀疏 MoE 主力种子（支持四阶段发育生长与原生 `--fsdp`）** |

```bash
# Adhara2.5 三阶段统一训练入口（支持 --fsdp 与 --compile）
python -m neural.trainer --stage pretrain --preset adhara25_0.5b --corpus corpora/train.jsonl --soul-dir souls/adhara25_0.5b
python -m neural.trainer --stage coconut  --soul-dir souls/adhara25_0.5b --corpus corpora/train.jsonl
python -m neural.trainer --stage grpo     --soul-dir souls/adhara25_0.5b

# 运行 2K -> 128K 大海捞针、无原文 DeltaNet 覆写与 SemanticHead 各向同性评测
python scripts/bench_adhara25.py --device auto
python scripts/eval_adhara25_longctx.py --soul-dir souls/adhara25_sandbox --device auto
```

### 2. 训练算力、显存与时长估算

| 硬件方案 | 推荐预设 | 训练配置摘要 | 峰值显存 | 预估真实吞吐 | 目标数据量与预计总耗时 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| **1× NVIDIA A800 / A100 (80G)** | **`1b` (1.06B)** | S1 `seq=2048` 54k + S2 `seq=4096` 22k + SimPO，BF16 + `torch.compile` | ~32–45 GB (`grad-ckpt`) | `17.5k–21.5k tok/s` | **~10.0B tokens / ~130–160h** | 单/双卡同一脚本自动切换 |
| **2× NVIDIA A800 / A100 (160G)** | **`1b` (1.06B)** | 同上（自动 `torchrun` NCCL DDP） | ~32–45 GB / 卡 | `33k–41k tok/s` | **~10.0B tokens / ~68–84h** | 约 3 天出炉 |
| **1× NVIDIA A800 / A100 (80G)** | `pro` (704M) | S1 68k（免重算）+ S2 28k (`4K`) + SimPO | ~48–62 GB | `22k–28k tok/s` | **~12.5B tokens / ~130–145h** | Chinchilla 满饱稳健档 |
| **1× RTX 4090 (48G)** | `mid` (363M) | S1 `seq=1024` 50k + S2 24k + SimPO，BF16 | ~32 GB | `~21k–25k tok/s` | **~5.4B tokens / ~70–75h** | 跑 `1b` (10B tok) 需开重算约 195–240h |
| **1×/4× 华为昇腾 910B (64G)** | `mid` / `pro` | CANN 8.0 + PyTorch 2.1 + HCCL DDP，原生 BF16 | ~30–40 GB / 卡 | 单卡 `12k–16k tok/s` | `mid` ~5.9B tok / 4 卡 ~21h | 支持 24h 自动停止无缝续训 |
| **2× 华为昇腾 910A (32G×2)** | `mid` (`Adhara2-0.3B`) | `bs=16, accum=2, chunk=512, fp16, grad-ckpt` + HCCL DDP | `15.0G` / 卡（HBM `17.3G`，实测） | **`15.7k–18.3k tok/s`（实测）** | `47.5k` 步 / `3.11B` tok（已完训） | FP16 0 溢出已双卡实测验证 |
| **1× RTX 3080 Ti (12G)** | `base` (146M) | `seq=512/1024`, BF16 + `grad-ckpt` | `7.2 GB`（实测） | **`~11,000 tok/s`（实测）** | 23k 步 / `0.85B` tok | 12G 可流畅部署 `1b` 推理 |

### 3. 推理常驻显存估算

- **`1b (1.06B)` 在线部署**：BF16/FP16 仅占 **`2.5–3.5 GB`**（含 4K–8K 精确上下文与动态快权重），多轮聊天显存恒定 $O(1)$；在 **Tesla P40 (24 GB，Pascal `sm_61`)** 上自动切换 **FP32** 运行，常驻仅占 **`~5–6 GB / 24 GB`**（`35–50 tok/s`）。
- **`mid (363M)` 在线部署**：BF16 仅占 **`~1.1–1.4 GB`**，纯 CPU 也可直接体验（用于 Hugging Face Free CPU Space 演示）。

---

## 二、语料体系与可复现配方

本仓库不直接打包数十 GB 第三方公开数据集，而是完整开源**全部原创种子/评测/偏好规则（`config/`）与一键清洗配比脚本（[scripts/build_corpus.py](scripts/build_corpus.py)）**，按 **70% 中文 / 25% 英文 / 5% 多语种** 清洗并剔除百科刷题与 AI 官腔/免责声明，任何人都可一键复现完整训练集。

### 1. 仓库内置原创种子、偏好对与评测集（`config/`）

| 文件 | 数量 | 用途 |
| --- | ---: | --- |
| [config/corpus_self_identity.jsonl](config/corpus_self_identity.jsonl) | 163 条 | 中英自我认知（弧矢七 / Adhara）、你我视角区分、零拒答反官腔 |
| [config/corpus_street_smart_18yo.jsonl](config/corpus_street_smart_18yo.jsonl) | 84 条 | 不懂就问现场学会、错误前提抓包、多轮自相矛盾、乱序/错别字理解 |
| [config/corpus_dev_concepts_nocode.jsonl](config/corpus_dev_concepts_nocode.jsonl) | 64 条 | 零代码块大白话软件开发流程、前后端/API/数据库/训练推理概念 |
| [config/corpus_time_awareness.jsonl](config/corpus_time_awareness.jsonl) | 21 条 | 相对时间跨度感知与时间窗记忆变化示范 |
| [config/corpus_thinking_seed.jsonl](config/corpus_thinking_seed.jsonl) | 35 条 | 日常 `<MEM>` 内心判断与真伪辨别种子 |
| [config/corpus_ai_bootstrap.jsonl](config/corpus_ai_bootstrap.jsonl) & [_en](config/corpus_ai_bootstrap_en.jsonl) | 152 条 | 基础 AI 认知与双语启动问答 |
| [config/preference_logic_pairs.jsonl](config/preference_logic_pairs.jsonl) | **459 组** | Stage 3 SimPO/ORPO 正负偏好对（0 泄漏） |
| [config/recall_episodes.json](config/recall_episodes.json) | 18 场景（12 中 + 6 英） | 反事实无原文记忆回忆训练/评测隔离题池（144 主语 / 432 候选值，`direct`/`distractor`/`correction`） |
| [config/sleep_probes.jsonl](config/sleep_probes.jsonl) | 64 条（中英双语） | 保护性睡眠默认回归探针（时空、算术、逻辑、诚实性、双语、常识、CS、身份边界） |
| [config/implicit_feedback_rules.json](config/implicit_feedback_rules.json) | 4 类双语规则 | 对话隐式不满识别规则（`too_verbose` / `lecturing` / `ooc` / `off_target`），零硬编码中文 |

### 2. 语料构建、可选合成与合入命令

```bash
# 1. 拉取公开语料并按 70/25/5 清洗、去重、打包（--smoke 可做纯离线冒烟测试）
pip install modelscope pyarrow httpx
python scripts/build_corpus.py --scale large --workers 10 --gzip

# 2. （可选）使用兼容 OpenAI 接口的 API 批量合成定制语料（内置熔断与断点续跑）
export ADHARA_SYNTH_BASE_URL="https://api.example.com/v1"
export ADHARA_SYNTH_API_KEY="your-key"
export ADHARA_SYNTH_MODEL="your-model"
python scripts/synthesize_corpus.py --concurrency 16

# 3. （可选）将额外手工补充对话过反模板防火墙并合入总包
python scripts/merge_supplements.py --corpora-dir ./corpora
```

---

## 三、完整训练、独立评测与权重导出

### 1. 一键全自动流水线（推荐）

所有正式训练脚本均自动完成：**启动零显存占用监控台 → 解压/构建语料 → Stage 1 → 备份 → Stage 2（默认启用反事实无原文回忆辅助损失 + 早停）→ 备份 → Stage 3 SimPO 偏好对齐**。

```bash
# 方案 A：NVIDIA A800 / A100 80G（自动识别 1 卡 140h 或 2 卡 70h NCCL DDP；支持 MODEL_PRESET=1b 或 pro）
MODEL_PRESET=1b ADHARA_CORPORA_DIR=/workspace/adhara2/corpora \
  nohup setsid bash scripts/train_a800.sh >/workspace/adhara2/train_adhara2_a800.log 2>&1 </dev/null &

# 方案 B：RTX 4090 48G（72h，20 层 mid 363M）
nohup setsid bash scripts/train_4090.sh >/workspace/train_adhara2.log 2>&1 </dev/null &

# 方案 C：华为昇腾 910A / 910B（自动探测卡数、32G FP16 vs 64G BF16、HCCL DDP 与 24h 断点续训）
bash scripts/prep_ascend.sh
MODEL_PRESET=mid BUDGET_TIER=1400 bash scripts/train_ascend.sh
```

### 2. 手动分阶段 CLI 命令

分段预训练时，`--steps` 指本次新增步数，`--schedule-steps` 指学习率计划的全程步数。首次启动时指定总长度，续训时保持相同的学习率配置和进程数。训练器按保存的全局步数继续，分别恢复每个进程的随机数状态。请将对话服务和预训练断点放在不同的目录，服务更新过的权重会开启新的优化器状态。

```bash
# Stage 1：从零训练（多卡请替换为 torchrun --standalone --nproc_per_node=2 -m neural.trainer）
python -m neural.trainer \
  --corpus corpora/stage1_fluency_multiturn.jsonl \
  --soul-dir souls/adhara2_1b \
  --preset 1b --vocab-size 32768 --memory-chunk-size 256 \
  --steps 54000 --batch-size 8 --grad-accum 8 --seq-len 2048 \
  --lr 2.5e-4 --min-lr 3.0e-5 --warmup-steps 1000 \
  --compile --grad-checkpoint --device cuda --dtype bf16 \
  --eval-prompt "你好呀，介绍一下你自己吧" --eval-think

# Stage 2：4K 长上下文 + <MEM> 逻辑 + 反事实无原文回忆训练 + 早停
python -m neural.trainer \
  --corpus corpora/stage2_logic_street_smart.jsonl \
  --soul-dir souls/adhara2_1b \
  --memory-chunk-size 256 --steps 22000 --batch-size 4 --grad-accum 8 --seq-len 4096 \
  --lr 4.0e-5 --min-lr 5.0e-6 --warmup-steps 250 \
  --recall-every 8 --recall-weight 0.1 --patience 15 --min-val-delta 0.002 \
  --rebuild-cache --compile --grad-checkpoint --device cuda --dtype bf16 \
  --eval-prompt "为什么爱因斯坦当年要发明电灯呢？" --eval-think

# Stage 3：无参考 SimPO/ORPO 诚实与逻辑偏好对齐
python -m neural.preference \
  --pairs config/preference_logic_pairs.jsonl \
  --soul-dir souls/adhara2_1b \
  --epochs 6 --lr 1.2e-5 --min-lr 2e-6 --beta 2.0 --gamma 0.5 \
  --pref-weight 1.0 --sft-weight 0.6 --grad-accum 4 --device cuda --dtype bf16

# 训练期独立监控面板（CPU 只读预览，不占训练卡显存）
python -m neural.monitor_app \
  --soul-dir souls/adhara2_1b --log-file train_adhara2.log \
  --host 0.0.0.0 --port 6006 --preview-device cpu
```

### 3. 纯神经回忆与全生命周期独立评测 CLI

这两个评测 CLI **严格绕过服务层、聊天历史和证据账本**，仅检验神经权重本身的记忆写入、干扰抵抗、事实更正与睡眠巩固能力（详参 [spec/memory_recall.md](spec/memory_recall.md) 与 [spec/continual_learning.md](spec/continual_learning.md)）：

```bash
# 四条件（空白 / 仅历史 / 仅记忆 / 历史+记忆）反事实成对翻转评测
python -m neural.eval_recall --soul-dir souls/Adhara2-0.3B --device auto --pairs 36 --seed 42

# 6 阶段全生命周期纯神经对照诊断（基线 -> 写入 -> 干扰 -> 更正 -> 睡眠 -> 重载）
python -m neural.eval_lifetime --soul-dir souls/Adhara2-0.3B --device auto --pairs 12 --seed 42
```

### 4. 打包干净权重用于 Hugging Face / ModelScope 发布

```bash
python scripts/export_model_release.py \
  --soul-dir souls/Adhara2-0.3B \
  --out-dir dist/Adhara2-0.3B \
  --hf-repo hoilai-ltd/Adhara2-0.3B
```

---

## 四、HTTP / WebSocket / OpenAI 兼容 API

> **多进程与公网安全提示**：每个 `--soul-dir` 仅允许运行**一个**写入进程；切勿无鉴权直接将 `/api/learning/*`、`/api/sleep`、`/api/brain/*` 等写入接口裸露到公网。

| 分类 | 端点 | 说明 |
| --- | --- | --- |
| **原生对话与流式** | `POST /api/chat` · `POST /api/chat/stream` · `WS /ws` | 支持 `user_id`、`memorize`（临时无痕设 `false`）、`evidence_mode`（`auto` 精确优先 + 语义混合 / `strict` 严格精确 / `off`），返回 `reply_origin` 与 `learning.implicit_feedback` |
| **OpenAI 兼容协议** | `GET /v1/models` · `POST /v1/chat/completions` | 暴露唯一自主模型 `adhara`；识别 `X-Adhara-User-Id` / `X-OpenWebUI-User-Id` / `user` 实现一人一脑隔离；自动屏蔽后台标题生成任务防污染 |
| **强制记忆注入** | `POST /api/memory/compile` · `POST /api/memory/inject` | 大白话转译为多视角神经记忆轨迹并高梯度写入显存快权重 |
| **反馈、投喂与睡眠** | `POST /api/feedback` · `POST /api/feed` · `POST /api/sleep` | 点赞/纠错写回权重并自动采集 `(chosen, rejected)` 偏好对；`/api/sleep` 执行保护性睡眠（支持混合 SimPO 与 `train_experts_only`，退化自动回滚） |
| **大脑生长与持久化** | `POST /api/brain/grow` · `POST /api/brain/prune` · `POST /api/save` | 手动扩容/修剪 Titans 动态记忆脑区与立即落盘 |
| **持续学习与微专家** | `POST /api/learning/{status,lookup,teach,next,prefer,grow_expert}` · `POST /api/learning/lab/{start,advance,cancel}` | 证据账本（`semantic=true`、`as_of`）、可信偏好对记录（`prefer`）、机主专属路由微专家原地生长（`grow_expert`）与限预算实验台 |
| **多租户安全与遥测** | `GET /api/security/status` · `GET/DELETE /api/users/{user_id}/memory` · `GET /api/brain/telemetry` · `GET /api/overview` | 防投毒拦截统计、单用户记忆槽检查/一键彻底擦除与多层实时遥测 |

---

## 五、全量自动化测试与防作弊验证

```bash
pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests
```

全部 **153 项测试** 覆盖零预训练/零硬编码中文 AST 防火墙、ByteBPE 零 `<UNK>` 编解码、Titans 跨文档 BOS 隔离、反事实无原文回忆、证据账本/实验台/64 探针保护性睡眠回滚、路由微专家自生长，以及 **`Adhara2.5` 分块 Gated DeltaNet、Learned NSA++ 块稀疏注意力、Nyström Sketch-ONSP、GICSB v2 零文本跨代热插拔、全块潜空间递归 + Coconut `<MEM>` + PRM 回溯、多轮 Agentic RLVR/GRPO 与 6× 四阶段零遗忘发育生长**。

---

## 六、社区共创路线图：迈向 `≤ 8B` 本地自生长活体大脑

我们的目标不是拼参数榜单，而是让**每一个普通人都能在本地显卡上养大一个会自己记住你、自己长参数、永远不遗忘旧回忆的 `≤ 8B` 活体神经大脑**（完整终极演进备忘录见 [docs/ADHARA_FRONTIER_ROADMAP.md](docs/ADHARA_FRONTIER_ROADMAP.md)）：

- [x] **Adhara 2（`v2`，永久保留于 `release/adhara2` 分支）**：3:1 混合注意力 + Titans 活体快权重 + 无原文反事实回忆 + 证据账本与自主实验台 + 64 探针保护性睡眠 + 路由微专家自生长 + 隐式负反馈个性化 SimPO 睡眠 + CUDA/昇腾 DDP 管线
- [x] **`hoilai-ltd/Adhara2-0.3B` 开源权重与代码同步发布**（`47.5k` 步 / `3.11B` tokens + `459` 对 SimPO 对齐；`eval_recall` `history_only = 79.17%`、`memory_only = 50.00%`；`eval_lifetime` 睡后 `retained 33.33% → 66.67%` 跨重启保持，完整 JSON 见仓库与 [MODEL_CARD.md](MODEL_CARD.md)）
- [x] **Adhara 2.5（`v2.5` 已合入 `main`）**：7:1 $O(L)$ 分块 Gated DeltaNet + Learned NSA++ 块稀疏 GQA + 稀疏 MoE + 全块潜空间递归推理/Coconut `<MEM>`/PRM 搜索/多轮工具交互 RLVR + Nyström Sketch-ONSP + 6× 四阶段零遗忘发育生长 + GICSB v2 零文本跨代灵魂总线 + 三阶段训练 CLI 与原生 `--fsdp`
- [ ] **下一阶段社区共创方向**（欢迎 PR、算力赞助与学术合作，见 [CONTRIBUTING.md](CONTRIBUTING.md)）：
  - 启动 **`Adhara2.5-0.5B`** 与 **`Adhara2.5-1.5B-A0.45B MoE`** 长程推理基座规模化预训练（三阶段 `pretrain → coconut → grpo` + FSDP）
  - 迈向 `Adhara3` 原生全模态早融合 + JEPA 潜世界因果预测双目标，以及 INT4/FP8 量化主干 + 高精度活体快权重/微专家混合推理

---

## 许可协议与引用

本项目源代码与官方发布的模型权重均基于 **[Apache License 2.0](LICENSE)** 开源。如果你在研究或项目中使用了 Adhara2，欢迎引用：

```bibtex
@software{hoilai_adhara2_2026,
  title   = {Adhara2: A From-Scratch, Self-Growing, Live-Weight Neural Brain},
  author  = {HoiLai (hoilai-ltd) and Adhara2 Contributors},
  year    = {2026},
  license = {Apache-2.0},
  url     = {https://github.com/umr-xiaomai/Adhara}
}
```
