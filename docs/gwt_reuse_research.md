# GWT / Eden → Adhara 复用试验记录

日期：2026-12-23 至 24（Asia/Singapore）。本次目标是筛选、实现和验证可复用的小机制，
不是把 GridWorld 智能体整体塞进语言模型，也不是从零完成通用语言预训练。

## 1. 工作区与保护边界

- 主源码：[Adhara-SRG](<README_ZH.md>)。
  外层目录只包了一层同名目录；此源码快照没有 Git 元数据，不能声称有可用的 Git diff。
  原生 SRG 是纯 PyTorch、无固定层栈、自路由单元池；EM 是另一条冻结开源基座路线。
  本次只做原生 SRG 的实验性训练侧扩展，不下载 EM 基座。
- 参考：[GWT-MVP](<gwt_mvp/README.md>) 有大量已有未提交改动，只读。
- 旁路：[inheritance research](<gwt_inheritance_research/research/inheritance/README.md>)
  是独立工作树，检查时干净，HEAD 为 `f7bab82c`。只读，不在其中产生新训练产物。
- 初始默认 Python 为 PyTorch `2.12.1+cpu`，没有 CUDA/XPU 后端；这是环境差异，
  **不是硬件不能训练**。用户提供的 [XPU 环境](<xpu-venv>) 为
  Python 3.12.10 / PyTorch `2.9.1+xpu`，已识别 Intel Arc B370，矩阵反向及真实 SRG
  前向、反向、贪心生成冒烟通过。没有修改/升级该环境。
- 说明：`gwt_mvp/`、`gwt_inheritance_research/` 与 `xpu-venv` 均为**仓库外**的本地私有研究树 /
  环境，不在本版本库内；正文中的这类链接只是标明来源的相对占位，克隆本仓库后并不存在。
  仓库内路径（`adhara_core/`、`scripts/`、`tests/` 等）可直接打开；`work/` 下的实验产物被
  `.gitignore` 排除，同样不在版本库中。复现命令里的 `<xpu-venv>` 请替换为你自己的 XPU 虚拟环境。
- 项目内新建隔离测试环境，复用系统 CPU PyTorch，只补齐 pytest 和源码策略检查依赖。
  原测试基线：162 passed，1 条第三方 pytest 弃用警告，263.68 秒。

## 2. 可以沿用什么

| 机制 | 实际源码依据 | 本次选择 | 边界 |
|---|---|---|---|
| 觉醒学习与离线整合分开 | [实际 sleep](<gwt_mvp/experiments/eden_agent.py#L1593-L1726>) | 固定预算、固定时刻的监督 rehearsal | 原实现训练世界模型/自模型，本次训练语言 CE；不是 RL 轨迹重用 |
| 预测误差参与竞争 | [Competition](<gwt_mvp/models/competition.py#L243-L286>) | 训练样本平均 token NLL 的 EMA 排序、20% 均匀覆盖 | 这是目标侧新假设；参考 buffer **并无**误差加权采样 |
| 同底座、配对、清洁出生 | [旧协议](<gwt_inheritance_research/research/inheritance/protocol.md#L13-L51>)、[重建](<gwt_inheritance_research/research/inheritance/runtime.py#L63-L112>) | 同 checkpoint 克隆四组、相同新任务顺序、独立进程冷启 | 样本不是独立种子，不能把几十道题当几十次独立实验 |
| 神经增量压缩与结构打乱对照 | [旧 codec](<gwt_inheritance_research/research/inheritance/genome.py#L140-L167>) | 附加 int8 delta 存储保真诊断 | 共享底座另计；解码仍为 FP32，不是推理量化或学习效率收益 |
| 点火、累积、不应期 | [Ignition](<gwt_mvp/models/ignition.py#L142-L367>) | 暂不接入主路由 | SRG 已有球面路由、重访阻尼；引入会改变缓存/因果/计算预算 |
| 重复/一致性后概念晋升 | [视觉候选](<gwt_mvp/models/visual_concepts.py#L474-L539>) | 暂不迁移 | 视觉逐维距离不能直接套球面 LM 潜空间；须按独立上下文去重 |

### 明确不照搬的陷阱

1. 参考名为 `_held_out_error` 的探针实际仍从训练 buffer 重抽，见
   [1642–1666](<gwt_mvp/experiments/eden_agent.py#L1642-L1666>)。
   睡前后还不是同一批题，不能称独立验证集泛化改善。
2. 参考 [recent 环采样](<gwt_mvp/learning/replay_buffer.py#L53-L68>)
   会混入非近期索引或重复加权；本次用明确的有界 ID 集，不拷贝此索引逻辑。
3. 全局误差不能直接充当每个路由单元的因果信用。
   [AttentionCredit 失败记录](<gwt_mvp/models/competition.py#L207-L228>)
   已记载 null world 中的伪差异。本次只做训练样本选样，不声称定位了责任单元。
4. “faithful replay”中的 logits 重算容差是数值一致性守卫，
   [容差脚本](<gwt_inheritance_research/research/inheritance/replay_tolerance.py>)
   不是抗遗忘算法。不能把放宽容差当成持续学习进步。
5. SRG 原有 [slot consolidation](<adhara_core/updater.py#L531-L585>)
   是不依赖文本 replay 的写槽到锁定单元转移，与本次监督 rehearsal 是不同操作。

## 3. 遗传研究应怎样解读

- [pilot01](<gwt_inheritance_research/research/inheritance/pilot01_report.md>)
  的小预算旧任务没有显示真实包优势，父代学习检查也没有证明可迁移增益。
  结论只限该任务/预算，不能解释为架构永远学不到东西。
- 后续 [128 KiB 单次传递](<gwt_inheritance_research/research/inheritance/forage_transfer01_report.md#L11-L38>)
  三家系真实包比训练前包出生存活均值多 68.0 步，较完整拷贝少 0.3 步。
  这是后续任务的正向描述性证据，推翻了“README 就是全部现状”的读法。
- [6 代报告](<gwt_inheritance_research/research/inheritance/forage_lineage_deep_report.md#L15-L28>)
  显示真包 G1 127 → G4 150 → G6 149，而训练前/打乱包约 57–63。
  但只有三家系、复用测试、固定地图，而且 [表格与选择贡献文字](<gwt_inheritance_research/research/inheritance/forage_lineage_deep_report.md#L41-L55>)
  存在算术/方向解释不一致，不能据此说选择作用为零或已找到表征上限。
- 后期 [deep audit](<gwt_inheritance_research/research/inheritance/forage_lineage_deep_audit.py>)
  不独立重放全部训练轨迹；两项 [variants](<gwt_inheritance_research/research/inheritance/forage_variants_report.md#L81-L95>)
  也未获同等独立审计。沿用共同底座、包身份校验和对照方法，不沿用过强结论。

## 4. 本次训练侧最小实现

- [ErrorReplayMemory](<adhara_core/replay.py>)：
  仅保存容量受限的训练数据整数索引与 Python float 误差，FIFO 准入、EMA 刷新；
  排名权重混入 20% 均匀项，不保存文本、标签、tensor、优化器或推理状态。
  数据集本身仍在训练进程内，**整个训练数据内存并不因此变成常数**。
- [四组实验入口](<scripts/bench_gwt_replay.py>)：
  原生小 SRG，固定两步、固定页数、FP32，不开写槽、不扩容、不用外部模型。
  共同基础阶段学习 old 与 anchor，随后学习 new。四组为 `no_replay / uniform /
  priority / shuffled`。所有组在同一阶段边界重建 AdamW，保持一致。
- 三种 rehearsal 共享相同 old-memory 成员；new 顺序、wake/sleep 时刻及优化器
  token-position 预算完全配对；所有组同量探测 memory 内训练样本 NLL。
- `shuffled` 每个 sleep 周期置换一次同组误差权重，保留权重谱/ESS，并保存具体
  分配、抽样轨迹与样本频数。它与 uniform 不同。
- `no_replay` 的 sleep 槽改练 new，是等优化预算而非等 new 曝光对照；主要比较
  应为 priority − uniform / shuffled，不能只挑 priority − no_replay。
- 全程不以评测决定早停、种子、参数或 checkpoint；全部预设组都导出。
  记录源码哈希、训练计划、训练/探测预算、每例答案 NLL 与自由生成。
- 每个导出仅含原生三个 portable 文件，fresh process 严格加载，在相同设备重新
  计分；检查贪心文本一致、NLL 容差和评测前后模型/路由 buffer 字节不变。
- 独立复核发现两个边界后已在正式运行前补强：memory 只准入基础训练中真正出现过
  的 old 样本，不足容量就失败；要求 `batch_size < capacity`，避免每步全取 memory
  使 priority 对照退化。保存基础阶段覆盖与训练集学习门槛（≥80%），未达标则如实
  报告不能解释为保持已学知识。原链路冒烟在此补强前运行，不能作为有效保持实验。

### 任务限制与预声明

这是**极弱的合成关联记忆实验**：相同的已知实体，训练句尾为 `.`/`?`，留出句尾
为 `!`。测试 query 与训练 query 精确不重合，但语义及实体高度重合。
anchor 是基础阶段学过而之后不重放的控制关系，不是独立自然语言语料。
答案 NLL 不等于自然语言语料 PPL。不能据此声称新实体泛化、开放域能力或语言预训练收益。
基础阶段和最终使用同一只读探针作描述性 before/after，不是一次性盲测；禁止据此调参。
开发冒烟种子与预设实验种子分开。三个种子只报告逐种子结果/配对均值，不作显著性结论。

## 5. 运行与产物

在主源码目录运行，输出必须是不存在的新目录，中断后不能覆盖重用。

```powershell
# CPU 测试，不修改用户的 XPU 环境
& '.\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests

# 用户已有 XPU 环境；开发链路冒烟，不作为学习结果
& '<xpu-venv>\Scripts\python.exe' -B -m scripts.bench_gwt_replay `
  --device xpu --seeds 101 --foundation-steps 160 --cycles 1 --wake-steps 1 --sleep-steps 1 `
  --out work/gwt_xpu_smoke_new

# 固定预设：3 seeds，160 基础步，4 × (8 wake + 8 sleep)，batch 8
& '<xpu-venv>\Scripts\python.exe' -B -m scripts.bench_gwt_replay `
  --device xpu --out work/gwt_xpu_pilot_20261223

# 零训练：全部基础权重的增量压缩与结构打乱诊断
& '<xpu-venv>\Scripts\python.exe' -B -m scripts.bench_gwt_delta `
  work/gwt_xpu_pilot_20261223 --device xpu --out work/gwt_xpu_delta_20261223

# 只读对账；输出必须在原 run 之外，且不能覆盖已有文件
& '.\.venv\Scripts\python.exe' -B -m scripts.audit_gwt_replay `
  work/gwt_xpu_pilot_20261223 --out work/gwt_audit_new.json
```

开发种子 101 的训练集可行性检查（160 步、不读取留出题）：首损失 5.78268，末损失
0.04546；old 16/16、anchor 16/16。正式种子为 41/42/43，未按留出结果选择种子。
任何未完成/失败目录只代表调试证据，不代表成功。

## 6. 三种子 XPU 实测：重放可用，误差优先未证明独立优势

原始 [计划](<work/gwt_xpu_pilot_20261223/plan.json>)、
[汇总](<work/gwt_xpu_pilot_20261223/summary.json>)、
[逐种子 CSV](<work/gwt_xpu_pilot_20261223_metrics.csv>)。
模型 **64,374 参数**、训练 padding 宽度 8、batch 8、FP32、两步自路由。
这是很小的机制可行性试验，不是可用聊天模型。

### 自由生成精确率与答案 token 平均 NLL

每个关系每种子 8 题；表中是三个种子等权平均，每种子权重相同。
NLL 越低越好，答案标签包含 EOS；不是自然语言语料困惑度。

| 条件 | old 正确率 | old NLL | new 正确率 | new NLL | anchor 正确率 |
|---|---:|---:|---:|---:|---:|
| 不重放 / extra-current | 16.67% | 2.80029 | 100.00% | 0.01759 | 29.17% |
| 均匀重放 | 91.67% | 0.07911 | 79.17% | 0.37407 | 37.50% |
| 误差优先重放 | 95.83% | 0.18623 | 83.33% | 0.23597 | 33.33% |
| 打乱误差权重 | 100.00% | 0.04184 | 75.00% | 0.39830 | 25.00% |

三个共同基础模型的训练集 old/anchor 均达到预声明的 ≥80% 学习门槛。
标点留出 old 初始为 22/24，anchor 为 23/24；seed 41 的初始 old 仅 6/8，
不能把“训练集学会”写成“所有留出已全对”。memory 容量 16 恰好覆盖本任务全部
old 训练句，因此这不证明更大任务里少量抽样记忆也能保持。

### 主要配对读数

- priority − uniform 的 old 正确率逐种子为 **+25 / 0 / −12.5 个百分点**；
  均值 +4.17，但 old NLL 均值反而 **+0.10712**（更差）。
- priority − shuffled 的 old 正确率为 **0 / 0 / −12.5 个百分点**；
  old NLL 均值 **+0.14439**（更差）。
- priority 的 new 均值比 uniform 高 4.17 个百分点，但逐种子为
  **+37.5 / −25 / 0 个百分点**；不是方向一致的学习收益。
- 不重放组 new 100% 的代价是 old 只剩 4/24。它还多见一倍 new 样本，
  不能把 replay 的所有差异都归因于选样机制。
- 所有方案未重放的 anchor 均明显遗忘（最终 25–37.5%，原为 95.83%）。
  **目前没有解决总体持续学习、选择性保持或零遗忘。**

结论：在这份固定小任务上，支持继续沿用“训练侧监督 rehearsal”的结构；
**不支持把误差优先设为默认，也不支持声称 GWT 竞争带来了已验证的 LM 架构优势。**
更简单的均匀重放应作为下一阶段保留的基线，误差优先保持实验选项。

### 预算、冷启与时间

- 每种子共同基础 160 次优化；每个后续条件 64 次优化。
  正式总计 `3 × (160 + 4 × 64) = 1,248` 次更新。
- 基础阶段总监督 token 7,680；12 个后续分支总监督 token 12,288；合计 19,968。
  这不含开发冒烟，也不把预测前向计为监督训练 token。
- 每个后续分支均为 4,096 个 padding 后 token-position、1,024 个有效监督 token、
  640 个训练误差探测 token-position。replay 分支 old/new 各 256 样本，
  no_replay 为 new 512 样本。优化预算相同，数据曝光不同。
- 后续分支训练加误差探测约 8.05–9.84 秒/分支。三个种子完整运行累计
  **324.60 秒**，包括基础训练、生成、导出和 15 次独立 Python 冷启动。
  这是墙钟记录，不是纯 GPU kernel 性能或 CPU/XPU 同配置加速比。
- **15/15** portable checkpoint 独立进程重载，贪心文本一致，warm/cold NLL
  最大绝对差 **0.0**；评测前后参数/路由 buffer 字节不变。没有会话态或在线写入。
- XPU 进程出现第三方 SYCL/PTI 重复订阅警告；它提示 profiler 的 kernel 时间可能
  不正确。本次没有使用 profiler 的 XPU kernel 时间作速度证据。

## 7. 增量压缩实测：能保存这次学到的结构，但不是持续学习算法

[诊断入口](<scripts/bench_gwt_delta.py>)、
[codec](<scripts/gwt_delta.py>)、
[诊断汇总](<work/gwt_xpu_delta_20261223/summary.json>)、
[事后依赖/制品复核](<work/gwt_xpu_delta_20261223_post_audit.json>)。

固定评测全部 41/42/43 三个基础模型，不从后续四组里选赢家；**零额外训练步**。
相同源码/版本/seed 重建各自共同随机底座，编码 foundation − base 的逐 tensor
int8 增量，绑定底座内容指纹；底座和目标的所有 buffer 必须逐字节不变。
对照为 base / 完整 foundation / int8 delta / tensor 内坐标打乱 delta。

| 条件 | old 正确率 | old NLL | anchor 正确率 | anchor NLL |
|---|---:|---:|---:|---:|
| 共同随机底座 | 0% | 5.74643 | 0% | 5.74613 |
| 完整已学基础模型 | 91.67% | 0.16037 | 95.83% | 0.07777 |
| int8 delta 重建 | 91.67% | 0.15986 | 95.83% | 0.07758 |
| 打乱 delta 重建 | 0% | 7.15892 | 0% | 7.19093 |

int8 重建在三种子各 24 个探针上的贪心文本与完整模型一致：**72/72**。
这不等于所有输入无损；NLL 有小幅量化变化，不能将微小下降称为学习提升。
打乱会破坏已有参数坐标结构，但“真增量比打乱好”不证明生物遗传、进化选择、
跨代积累、出生后学习速度或相对普通 checkpoint 的能力优势。

### 实际字节，逐 seed 相同

| 项目 | 字节 |
|---|---:|
| int8 values + FP32 scales 的逻辑载荷 | 64,562 |
| 包含元数据与归档开销的实际 delta 文件 | 89,793 |
| 原完整模型权重文件 | 278,610 |
| 必须另存的共同底座（三文件合计） | 280,045 |

实际 delta 文件是原模型权重文件的 **32.23%**，不是“包含底座的总压缩率”。
首次部署底座 + delta 共 **369,838 字节**，比直接送完整 portable 模型更大；
只有底座已共享、重复分发多个增量时才可能节省传输/归档。
解码恢复 FP32，**没有减少本模型推理参数内存，也没有测出推理加速**。

12/12 条件的独立冷启动通过，warm/cold NLL 最大绝对差 0。
诊断累计墙钟 284.45 秒，主要包括生成与独立进程启动；没有训练优化器。
事后再次核验了 pilot 和诊断源码依赖哈希、原始基础模型和候选文件哈希、
原始 full 计分与 pilot before 一致，以及包重解码后的参数/buffer 字节精确一致。
**历史初始随机底座没有在训练开始前单独保存哈希**，所以底座同源只据相同
源码/版本/seed 的可重建路径，不能伪称有历史底座逐位对照证据。

## 8. 验收范围与后续优先级

- 最终全套组合回归：**242 passed，0 failed，1 条第三方 anyio/pytest 弃用警告，
  264.75 秒**。原测试基线为 162 passed，本次新增 80 项均已纳入组合回归，
  包括纯 PyTorch/无正则源码策略、已有缓存/隔离/训练测试及新实验工具测试。
  测试使用项目内 CPU 环境，XPU 的训练/冷启/缓存另以上述实测记录为据；
  没有声称在 XPU 上运行了全部 242 项测试。
- [独立记录/制品审计](<work/gwt_xpu_pilot_20261223_audit_final.json>)
  **812 项通过，0 项失败**，状态是 `passed_with_limitations`。审计器独立重建
  合成数据、BPE、随机采样计划、基础训练覆盖、memory 准入、四组选择轨迹、
  固定预算与汇总；核对文件哈希、三文件导出、已记录的独立 PID 和冷启计分。
  它不载入模型、不重新生成答案、不独立重跑 optimizer；“812 项”不是 812 个
  独立学习实验。审计器与源码策略检查定向运行 15 passed。
- [XPU 缓存抽检](<work/gwt_xpu_cache_audit_20261223.json>)：
  每种子 priority 模型的 old/new/anchor 各一题，共 9/9，cached 与 full-prefix
  贪心 token ID 一致。这是抽检，不代表所有长度/形状均已覆盖。
- 不宣称独立重跑了每个 optimizer 步骤；记录/制品一致性与真正的独立训练复现是
  不同证据层级。初始 memory 子集 batch 的误差没有单独落盘，不能伪称精确重建
  了 EMA 初值；后续审计必须披露这个限制。
- 默认模型、推理服务、正式训练入口、原 checkpoint 格式未修改；新增模块是
  研究工具。core 的自动设备选择目前仍不是通用 XPU 适配；只有本实验的显式
  `--device xpu` 路径已在用户环境实际验证。

### 建议下一轮，不在本轮盲目放大训练

1. 以均匀 rehearsal 为基线，改用更多独立关系、实体组合与真实训练/验证语料，
   memory 仅保留旧任务一小部分；另留完全未参与训练的自然语言 NLL 集。
2. 单独检验 anchor 遗忘：覆盖多任务的分层 memory vs 只存 old，匹配有效 token
   与更新次数，别用测试损失决定保留哪些样本。
3. 在采样规则固定后预先增加种子和任务，再比较 priority、uniform 与 shuffled；
   当前三个种子且方向不一致，不值得据此把 priority 接入默认训练。
4. 如确需移植 ignition/slot 晋升，另做等路由预算、因果滞后误差、文档隔离和
   cache/full-prefix 的独立消融；不把本次训练选样收益偷换成主干结构收益。
5. codec 先作为重复分发的存储机制；更多输入/更大模型的功能敏感性、多代重复
   量化损失和恢复后学习能力必须分别验证。

## 9. 第二轮稀疏 memory 试验（正在执行）

针对上一轮的关键限制，本轮将 24 条 old 监督样本按实体成对分成两半：12 条
（6 个完整实体事实，两个标点句式）允许进入 replay memory，另外 12 条来自
另外 6 个事实，只在最终评测检查 old-task transfer/retention。这样不会把同一
事实的另一个标点变体误计成“未重放事实”。memory 资格要求 foundation 阶段确实
见过这一事实的两个旧句式。四组仍使用固定的 wake/sleep 时刻和 token-position 预算。

new 和 anchor 各自使用与 old **不同的随机关系映射**，避免三个任务共享同一映射而
人为降低干扰。另有 18 道未进入训练 tokenizer、训练样本、priority、early-stop 或
选种过程的模板留出题：每类 6 道，实体和答案集合仍来自训练世界，**只检验模板变体**，
不是新实体、开放域事实或自然语言语料泛化。最终前 foundation 只评 old/new/anchor；
模板留出只在各预设分支完成后评一次。

三种子预设为 51/52/53，foundation 每种子 160 步，memory=12、训练批=8，4 个周期，
每周期 8 wake + 8 sleep。条件为 `no_replay / sparse_uniform / sparse_priority /
sparse_shuffled`。每种子完整基础训练仍需按独占目录运行；两次此前中止的目录
`gwt_xpu_sparse_pilot_20261224` 和 `gwt_xpu_sparse_pilot_b_20261224` 都是部分产物，
分别因分组键疏漏、同事实句式跨组而停止，**不纳入结果**。修正后有效 run 使用新目录
`gwt_xpu_sparse_pilot_c_20261224`。训练结果与审计完成后再补最终表格、预算和结论。

## 10. 第二轮结果：均匀 sparse rehearsal 保持 memory；误差排序无稳健增益

有效正式产物：[完整报告](<work/gwt_xpu_sparse_pilot_c_20261224/summary.json>)、
[逐种子任务 CSV](<work/gwt_xpu_sparse_pilot_c_20261224_metrics.csv>)、
[配对差简表](<work/gwt_xpu_sparse_pilot_c_20261224_metrics_summary.txt>)、
[最终记录审计](<work/gwt_xpu_sparse_pilot_c_20261224_audit_final.json>)。
三种子全部完成，独立审计 **404 项通过、0 项失败**（状态 `passed_with_limitations`）。

### 逐任务三种子等权平均

正确率/答案 NLL；NLL 越低越好。

| 条件 | memory 内 old | 未重放 old | new | anchor | 模板留出 old/new/anchor 正确率 |
|---|---:|---:|---:|---:|---:|
| 不重放 / extra-current | 27.8% / 2.6589 | 33.3% / 2.5452 | 100% / 0.0020 | 27.8% / 2.6705 | 16.7% / 22.2% / 22.2% |
| sparse 均匀 | 100% / 0.0239 | 27.8% / 1.6263 | 72.2% / 0.3373 | 33.3% / 1.4942 | 5.6% / 22.2% / 16.7% |
| sparse 误差优先 | 100% / 0.0238 | 27.8% / 1.3912 | 88.9% / 0.2471 | 34.7% / 1.5264 | 22.2% / 16.7% / 27.8% |
| sparse 打乱误差权重 | 100% / 0.0489 | 16.7% / 2.0277 | 65.3% / 0.5072 | 33.3% / 1.7779 | 11.1% / 16.7% / 0% |

memory 容量覆盖**全部 old facts 的一半**（6/12 个实体，每事实的两个标点句式一并
进入或排除）。未重放 old 只剩 27.8% 均值正确率，所以 sparse rehearsal **不会
自动保留 memory 外事实**。anchor 同样掉至 33.3–34.7%，模型没有学会同时保留全部旧任务。
均匀与 priority 的 memory 内 old 都达到 100%；这说明高重放收益局限在记忆条目。

### 误差优先是否比均匀稳定更好？

priority − uniform 正确率差，seed 51/52/53：

- new：**+16.7 / +16.7 / +16.7 个百分点**，这组短合成任务里方向一致；
- old_unreplayed：**+16.7 / −16.7 / 0**；anchor：**+16.7 / −4.2 / −8.3**；
- independent_old：**+33.3 / 0 / +16.7**；independent_new：**0 / 0 / −16.7**；
  independent_anchor：**0 / 0 / +33.3**。

priority 的新任务平均 NLL 为 **0.2471**，低于 uniform 的 **0.3373**；old_unreplayed
NLL 也更低（1.3912 vs 1.6263）。但 independent_new NLL 更差（2.6474 vs 1.9814），
anchor NLL 也略差（1.5264 vs 1.4942）。因此本轮是**局部正向信号，尚非稳健通用优势**。
这里只有 3 个独立 seed，仍是合成模板族，验证共享实体与目标映射；不能外推到自然语言、
新实体事实或真实用户持续学习。

打乱误差权重在三个 seed 上都比 priority 的 new 正确率低（−20.8 / −41.7 / −8.3），
但其逐任务变化包含不同程度的方差。它说明保留误差与样本对应关系在这个实验里可能有用，
不能据此把 priority 接入默认 trainer；仍需更多 seed、真实语料和完全独立验证集。

### 预算与核验

- 每分支 64 次 optimizer 更新，4,096 padded positions / 1,024 supervised tokens；
  每种子误差探测预算 480 positions。均匀、priority、shuffled 三个 replay 分支均
  old/new 各训练 256 个样本；no_replay 用 512 个 new 样本。
- 60 个 warm/cold checkpoint 评测记录全部核验；cold 贪心输出一致，最大答案 NLL
  差 **2.38×10⁻⁷**，低于预声明数值容差。Windows 上 XPU 仍有第三方 SYCL/PTI
  重复订阅警告；本次不把 profiler GPU 时间用作速度依据。
- 审计在不载入模型、不重复 optimizer、不声称独立重跑 logits 的前提下，重建数据、
  tokenizer、seed、事实级 memory 资格、四组抽样、预算与汇总；核对 portable 文件、
  冷启记录与训练时源码依赖。审计器在训练后修改为按容差检查 NLL 和规范 Windows
  路径；**训练运行时的三份源依赖哈希仍通过**。不要把它说成独立复现完整训练轨迹。
- 最终 CPU 全套回归为 **251 passed，0 failed，1 条系统 anyio 弃用警告**，耗时
  808.72 秒。XPU 上运行的是三种子 pilot 与 cold-eval，不是全部 pytest。
- 两次中止目录 `gwt_xpu_sparse_pilot_20261224` 和 `..._b_...` 保留但不纳入结果：
  前者是 foundation 门槛字段错名，后者将标点变体跨在 memory/非 memory 分组。第三轮
  修为**按实体事实成对分组**后才是有效 run `..._c_20261224`。

结论：可把**均匀 sparse rehearsal**作为稳妥基线，误差优先保留为实验选项；本轮在
new 获取上得到一致正向差异，但旧任务保持和独立模板验证方向混合。它没有解决多任务
遗忘，也没有达到真实语言验证的证据标准。下一阶段需要现实语料切分、完全未参与训练的
自然语言验证文本、更多独立 seed，以及先锁定任务/超参再评测。

## 11. 六 seed 扩展：局部收益缩小，独立模板仍不支持通用结论

在相同固定协议下增加 seed 54/55/56 后，合并统计覆盖 **51–56 共 6 个独立 seed**：
[六 seed 汇总](<work/gwt_xpu_sixseed_20261224_summary.json>)、
[逐题 CSV](<work/gwt_xpu_sixseed_20261224_metrics.csv>)。
新增 run 的审计为 **404/404 通过**，旧 run 也保持 404/404；两次审计均为
`passed_with_limitations`。

六 seed 等权平均：

| 条件 | memory old | 未重放 old | new | anchor | independent old/new/anchor |
|---|---:|---:|---:|---:|---:|
| no replay | 22.2% | 22.2% | 100.0% | 26.4% | 16.7% / 27.8% / 25.0% |
| sparse uniform | 100.0% | 26.4% | 65.3% | 26.4% | 19.4% / 19.4% / 19.4% |
| sparse priority | 100.0% | 27.8% | 74.3% | 29.9% | 25.0% / 13.9% / 22.2% |
| sparse shuffled | 97.2% | 22.2% | 57.6% | 29.9% | 22.2% / 19.4% / 8.3% |

priority − uniform 的正确率差为：memory old **0.0pp**，未重放 old **+1.4pp**，
new **+9.0pp**，anchor **+3.5pp**；独立模板 old **+5.6pp**、new **−5.6pp**、
anchor **+2.8pp**。new 的局部正向差异在六 seed 中仍存在，但独立 new 模板方向相反，
而且所有独立模板都共享训练世界的实体和答案集合。误差优先仍只能作为研究选项，不能
成为默认训练机制，更不能作为 GWT 主干架构收益的证据。

扩大样本后更清楚的结论是：**rehearsal 的效果主要来自记忆条目本身**。memory 外的
old facts 和 anchor 没有同步恢复；均匀重放足以取得 memory 内保持，误差排序没有展示
稳定、独立的额外收益。下一步若要继续，应优先接入真实训练/验证语料，或增加按任务/事实
分层的 memory，而不是继续扩大同一组模板。

## 12. 遗传研究机制的最小迁移：clean-birth gate + 全 SRG delta factorial

这次把研究树中最关键的前置门槛和出生分解迁移到 Adhara：
[实现](<scripts/bench_gwt_inheritance_gate.py>)、
[协议测试](<tests/test_gwt_inheritance_gate.py>)、
[只读审计器](<scripts/audit_gwt_inheritance_gate.py>)、
[正式结果](<work/gwt_xpu_inheritance_gate_20261224/summary.json>)、
[最终审计](<work/gwt_xpu_inheritance_gate_20261224_audit_final.json>)。

### 迁移的机制

1. 先训练共同 foundation，再从同一 foundation 复制 parent；只在 new 关系上训练
   parent，foundation 与 parent 的学习结果分开记录。
2. 只有当 parent 相对 birth 的 new 平均 NLL 至少下降预设阈值、且 greedy accuracy
   不下降时才算 `learning_gate=true`。这沿用研究树的原则：父代没有学到可清洁重建的
   内容时，停止解释 transfer。
3. gate 之后比较四种 clean-birth 条件：`prelearn`（birth）、`full`（无损 parent
   上界）、`int8`（delta 解码）和 `surrogate`（打乱 delta 坐标）。所有条件独立
   portable 导出和 cold-eval。

### 结果

3 个 seed（61/62/63）均通过 learning gate。三 seed 等权平均：

| 条件 | old 训练关系 | new 关系 | anchor | independent new 模板 |
|---|---:|---:|---:|---:|
| prelearn | 90.3% | 23.6% | 83.3% | 27.8% |
| full | 22.2% | 100.0% | 22.2% | 27.8% |
| int8 | 22.2% | 100.0% | 22.2% | 22.2% |
| surrogate | 50.0% | 12.5% | 54.2% | 22.2% |

full 相对 prelearn 说明 parent 确实学到了 new 关系；int8 与 full 的 NLL/正确率几乎
一致，说明当前全模型 int8 delta 在这个小实验上没有明显压缩损失；surrogate 的 new
正确率显著下降，说明参数坐标对应关系对行为有影响。这里的 `int8` 是**全 SRG 参数
delta**，包含表征、路由、单元池等所有 named parameters；它不是 Eden 的 policy-only
遗传包，不能把结果称为生物遗传或 policy inheritance。

### 证据边界

- 这是一次 parent→birth transfer 诊断，不包含 selection vs random、亲本池、多代
  lineage，也不测死亡驱动或不冻结表征。
- `full` 是无损上界，不是可部署遗传包；`surrogate` 保留量化值分布、scale 和张量
  形状，不是 blank control。
- 训练、评测和验证仍是当前合成 curriculum；independent 模板共享实体与答案世界，
  不代表开放域泛化。
- 正式 audit **87 项通过、0 项失败**，但早期 formal plan 没有记录训练 PID，因此
  审计只能做 cold PID 的内部一致性核验，不能证明 cold PID 与训练 PID 不同；后续新
  运行已在 plan 中补上 train_pid 字段。
- XPU 仍会出现 SYCL/PTI 重复订阅警告；没有使用 profiler 时间下结论。

这一步确认了研究树中最有价值的规律：**先做 learning gate，再做 clean-birth
factorial**。下一步若要更贴近 Eden，需要先定义 Adhara 的 shared/personal 参数白名单，
再做 policy-only 或 personal-subgraph codec；在此之前，不应把全模型 delta 结果包装成
Eden 式遗传。
