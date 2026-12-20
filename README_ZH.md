# Project Adhara（`Adhara-SRG` — Self-Routing Graph）

[English](README.md) | [架构总览](ARCHITECTURE.md) | [完整规格书](docs/ADHARA_SRG_SPEC.md) | [项目历史与演进](docs/ADHARA_HISTORY_ZH.md)

**Adhara-SRG（v3.0）** 是一套从零重构、纯 PyTorch 实现的 **无层叠自路由、可在线非零扩容神经基础架构** —— 零预训练权重、零外部大模型库、零第一方正则表达式、零内置规则/知识表、默认零对话历史。

> 历史版本 `Adhara 2` 与 `Adhara 2.5` 均已完整归档于 Git 标签 `v2`、`v2.5` 及分支 `release/adhara2`。

## 核心架构特性

1. **彻底取消固定层序（`SequenceOpPool` + `PagedUnitPool`）**：精确 M-RoPE 因果注意力算子（`LatentAttnOp`）、线性分块 WY Gated DeltaNet 算子（`DeltaRecurrentOp`）与成千上万个分页计算单元共存于同一个球面 `routing_state` 空间；所有注意力算子共享一份极窄的每步 `SharedLatentKV` 潜态缓存（不漏前文、KV 不膨胀）。每个激活单元同时输出残差增量与 **状态转移投影（`Transition Projection, E_i h_i`）**，自主决定下一步路由跳转到哪些算子和计算单元。
2. **激活参数不变、非零继承扩容（`Subspace Split Expansion, SSE`）**：彻底抛弃“初始化全 0 专家再从零练”的路线。扩容时按正交主方差轴挑选高冲突父单元，**完整复制已训练的非零权重到新页**并采用 `Paired Exclusion`（配对互斥 + 耦合 `Revisit Damping`）——新单元诞生第 0 步即可直接工作，分裂输出扰动趋近于零，总参数从 `0.104B` 扩至 `0.314B`（3 倍）而每 Token 激活参数量保持恒定。旧页支持 `freeze_page_int8()` 释放优化器状态并将存储压缩至 1/3 以下。
3. **单池双态持续学习（`Writable Slots` + `Locked Units`）**：零外挂第二套快权重模块。锁定的基础单元（`lock_factor -> 1`）与在线可写槽位（`writable_mask=True`）共用同一个 `PagedUnitPool`。普通对话只观察用户发言（绝不回流模型自生成回复，背景槽 `m=0` 吸收假设与闲聊），经 `OnlineSlotWriteHead` 原地单步 Delta 写入可写槽位；`OfflineConsolidator` 对冲突锁定单元执行定向 SSE 分裂覆写、节点级精确 0 掩码局部巩固、原地 `promote_slots` 锁定并补充新可写槽，若 `RetentionGuard` 检测到旧能力退化则逐位原子回滚。

## 最小公开查验规模实测账本（`verify_0.1b`）

| 阶段 | 分页规模（`512 units/page`） | 总参数量 | 每 Token 唯一激活参 | RTX 3080 Ti 12GB BF16 实测峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| 初始 3 页 | 3 页（1,536 单元） | `102.58M`（`0.103B`） | `50.09M`（`0.050B`） | `4.20 GB`（`bs=2`）/ `5.85 GB`（`bs=4`） |
| +1 页 SSE 扩容 | 4 页（2,048 单元） | `128.83M`（`0.129B`） | `50.09M`（`0.050B`） | — |
| 11 页扩容目标 | 11 页（5,632 单元） | `312.56M`（`0.313B`） | `50.09M`（`0.050B`） | `9.44 GB`（全可训 `bs=2`）/ `10.41 GB`（冻 8 页 INT8 `bs=4`） |

*以上参数与显存均在 RTX 3080 Ti 12GB（`seq_len=512`）实测。在标准开源 WikiText-103（123 万训练 token、共享从零 `ByteBPE v2` `V=4096`、`d=256`、8 步/8 层）留出验证集上，`Adhara-SRG`（`5.10M` 激活）取得 **`86.18` Val PPL**，显著优于同激活 Dense Transformer（`130.12`）与同规模 Layered Sparse MoE（`133.64`）；`E_i -> 0` 消融导致路由变化 `74.5%`、PPL 恶化至 `91.68`；实时 `2 -> 4` 页 SSE 扩容瞬间留出 PPL 漂移仅 `-0.054` / `+0.030`。*

## 快速验证

```bash
pip install -r requirements-dev.txt
python -B -m pytest -q tests
```

运行权重结构解剖、`E_i -> 0` 转移消融与动态路由拓扑导出：

```bash
python scripts/verify_audit.py --preset verify_0.1b
```

运行三臂同算力基准测试（`Adhara-SRG` vs `Dense Transformer` vs `Layered Sparse MoE`）：

```bash
python scripts/bench_three_arm.py --steps 40
```

在 GPU 上启动 `0.104B-A0.052B -> 0.314B-A0.052B` 渐进 SSE 预训练：

```bash
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```
