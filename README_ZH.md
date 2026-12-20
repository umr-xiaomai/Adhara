# Adhara · 弧矢七

[English](https://github.com/umr-xiaomai/Adhara) · [公开模型](https://huggingface.co/hoilai-ltd/Adhara2-0.3B) · [架构](ARCHITECTURE.md) · [实验数据](evaluation/weight_only_audit.json) · [项目历史与交接](docs/ADHARA_HISTORY_ZH.md)

Adhara 研究一个具体问题。与模型对话、教它新知识之后，去掉历史消息、关闭服务，单独带走权重、分词器和配置，它还能答对多少？再换一种问法，它能用上刚学到的内容吗？

默认聊天只提交本轮问题。语言模型生成回复后，通过写入检查的对话可以更新快权重。用户还可以明确给出正确答案或偏好，让同一模型在保护性睡眠中训练微专家或部分主干。

## 现有水平

公开的 **Adhara2-0.3B** 使用 20 层 Transformer、分组查询注意力和 Titans 式快权重。**Adhara2.5** 提供 DeltaNet、稀疏注意力、MoE 等实验配置。当前公开权重保持原样。

| 评测 | 结果 |
| --- | ---: |
| 不写入、无历史，候选二选一 | 36/72 |
| 仅快权重，候选二选一 | 36/72 |
| 仅带历史，候选二选一 | 57/72 |
| 同一问题先后在两个独立副本写入相反事实，仅靠快权重两边都答对 | 0/36 组 |
| 明确教学后自由回答原题，仅快权重 | 0/36 |
| 开启受保护的在线更新后自由回答原题 | 5/36 |
| 同样开启更新，换一种问法 | 1/36 |

二选一按答案平均对数概率打分。自由生成每组教 12 题，使用三组随机种子，逐组从原权重开始。答题时不提供候选，贪心生成最多 16 个 token。独立进程重载后能复现结果。64 步投影续训副本在无历史二选一上仍为 50%，未替换公开模型。现阶段最需要提高的是换问法后的召回和新题迁移。

## 使用公开模型

在项目根目录使用 Python 3.11 或更新版本，根据运行环境安装 PyTorch。以下命令将原权重放入独立目录。指定的目录没有 `soul.pt` 时，服务会初始化随机模型。

```bash
python -m pip install torch -r requirements.txt huggingface_hub
hf download hoilai-ltd/Adhara2-0.3B soul.pt config.json tokenizer.json meta.json --local-dir souls/base
python -m neural.serve --soul-dir souls/base --device auto --read-only --host 127.0.0.1 --port 8766
```

打开[对话页](http://127.0.0.1:8766/chat)、[模型状态](http://127.0.0.1:8766/brain)或[监控页](http://127.0.0.1:8766/)。结束预览后，另存一个个人副本进行学习。

```bash
python -m scripts.export_model_release --soul-dir souls/base --out-dir souls/personal --personal
python -m neural.serve --soul-dir souls/personal --device auto --online-update-every 4 --auto-sleep-every 64
```

`--online-update-every 4` 表示每 4 轮获准写入的机主对话尝试一次慢权重更新。明确教学与纠错会立即触发尝试。该参数默认为 0。快权重仍可按轮写入。`--auto-sleep-every` 控制定期睡眠，默认 64。`--online-experts-only` 可将自动更新限制在微专家。

## 对话与教学接口

| 操作 | 调用方式 |
| --- | --- |
| 普通聊天 | `POST /api/chat`、`POST /api/chat/stream` 或 `/ws`，使用 `text`。默认 `use_history=false`，可显式传 `recent_turns` 或开启本次会话上下文。`memorize=false` 可关闭本轮学习。 |
| 兼容接口 | `POST /v1/chat/completions` 使用调用方提交的多轮消息。测纯权重时只发当前问题。 |
| 教学 | `POST /api/learning/teach`，提交 `question` 和 `answer`。`learned=true` 表示执行了写入。需再次提问测量效果。 |
| 反馈 | `POST /api/feedback`，提交 `turn_id`、`value`，可附上 `corrected_target`。 |
| 偏好 | `POST /api/learning/prefer`，提交 `prompt`、`chosen`、`rejected`。 |
| 睡眠与保存 | `POST /api/sleep` 尝试巩固，`POST /api/save` 保存机主模型。 |

旧的查表、注入接口和 `evidence_mode` 参数已移除。历史记录、训练回放、反馈队列和评测答案均不用于检索回复。使用旧客户端时请同时检查客户端发送的消息。

## 个人模型与发布

先保存，再导出至新的空目录。

```bash
python -m scripts.export_model_release --soul-dir souls/personal --out-dir souls/portable --personal
```

个人导出只有 `soul.pt`、`config.json`、`tokenizer.json`，保留机主快慢权重、动量、增长的结构与专家，不带其他用户、反馈、练习进度和会话状态。该副本仍可能包含学到的私人信息。公开发布只能使用经审查的非个人训练源。公开导出会复位快权重、移除增长的记忆库并过滤元数据，无法清除已经写进慢权重的信息。

可写服务适用于受信任环境。用户 ID 用来选择快权重槽，不能作为身份认证。不同用户共用慢权重。对外演示使用 `--read-only`。内置关键词表已移除，默认保留重复度、数值异常、信任度等检查。需要特定内容限制时，部署方可通过 `ADHARA_WRITE_POLICY` 提供外部写入策略。

## 训练与复测

```bash
python -m neural.trainer --stage pretrain --preset tiny --corpus corpora/train.jsonl --soul-dir souls/experiment --steps 100 --grad-checkpoint --recall-every 8 --transfer-every 32
python -m neural.train_memory --source souls/base --output souls/tune --device cuda --steps 64 --transfer-every 8
python -m neural.eval_recall --soul-dir souls/base --pairs 36 --seed 42 --device cuda --no-generation
python -m scripts.eval_portable --soul-dir souls/base --pairs 6 --seed 42 --device cuda --adapt
python -m neural.eval_continual --soul-dir souls/base --device cuda --chat-sleep --seeds 52 53 54
```

训练集由外部提供。`neural.train_memory` 适用于 Titans 架构。完整训练器另有 `coconut` 和 `grpo` 阶段，支持 `--fsdp`。分次续训时从首次运行开始固定 `--schedule-steps`、学习率参数和训练进程总数，`--steps` 表示本次追加步数。推理和优化器存档请分目录保存。

使用语料脚本时，设置以下外部输入。

- 将训练数据放在独立目录，设置 `ADHARA_CORPORA_DIR`。在该目录准备非空的 `seeds.jsonl` 后，运行 `python scripts/build_corpus.py --smoke` 即可离线构建两个阶段的小样本。完整构建会下载外部数据集。
- `scripts/synthesize_corpus.py` 通过 `--curriculum` 读取外部 JSON。按类别和语言（`zh`、`en`）提供 `system`、`prompt`、`themes`，提示可使用 `{theme}` 与 `{batch_size}`。
- 硬件训练脚本使用 `ADHARA_PREF_PAIRS` 指定偏好对文件，`ADHARA_EVAL_PROMPT` 指定试生成提示。回忆训练可通过 `ADHARA_RECALL_DATA` 读取自备对照样本。

### 延伸阅读

- [回忆训练与消融](spec/memory_recall.md)介绍训练数据格式、候选打分和独立重载。
- [对话学习与睡眠](spec/continual_learning.md)介绍教学、偏好、保护和回滚。
- [技术路线图](docs/ADHARA_FRONTIER_ROADMAP.md)记录后续研究方向。
- [贡献指南](CONTRIBUTING.md)列出全量测试及第一方源码禁用正则的范围。

[Apache-2.0 许可](LICENSE) · [GitHub 源码](https://github.com/umr-xiaomai/Adhara)
