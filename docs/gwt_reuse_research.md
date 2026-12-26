# GWT / Eden → Adhara 复用试验记录

日期：2026-12-23 至 24（Asia/Singapore），第三轮为 2026-12-26（§13），第四轮为 2026-12-26 晚至 27 凌晨（§14）。本次目标是筛选、实现和验证可复用的小机制，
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

## 13. 第三轮：Eden 抽象概念与"提问→思考→验证"链路的最小迁移

日期：2026-12-26。这一轮只回答两个问题：Eden 里关于**抽象概念怎样形成**、以及
**提问→思考→验证**链路的机制，在不改 Adhara 架构的前提下能否搬进 SRG；搬进来以后
是否有益。实现：[共享课程与原语](<scripts/gwt_abstract_common.py>)、
[假设→验证](<scripts/bench_gwt_hypothesis.py>)、[置信门](<scripts/bench_gwt_confidence_gate.py>)、
[惊奇锻造](<scripts/bench_gwt_forge.py>)、[只读审计器](<scripts/audit_gwt_abstract.py>)；
[单元测试](<tests/test_gwt_abstract_common.py>)与[协议测试](<tests/test_gwt_transplant_benchmarks.py>)。

### 13.1 提取了哪些机制，各自落到哪里

| Eden 机制 | 实际源码依据 | 本轮的处理 | 实验 |
|---|---|---|---|
| 只在惊奇时锻造概念；新概念的 key 锚定当次签名；重复够多次才从 candidate 升为 active | [ConceptSpace.observe](<gwt_inheritance_research/models/concepts.py#L107-L146>)、[锻造门槛](<gwt_inheritance_research/experiments/eden_agent.py#L1433-L1464>) | 训练中按累计惊奇选父单元做 SSE 分裂，并朝"惊奇加权的路由签名"方向切开；对照为按方差选父、同父不同方向、随机同数 | A |
| 自上而下预测：带着刚选的动作预测下一步各感觉通道的输入；预测误差相对运行均值，是连续比值而不是二值 | [误差与基线](<gwt_inheritance_research/experiments/eden_agent.py#L1329-L1384>)、[预测](<gwt_inheritance_research/experiments/eden_agent.py#L1385-L1401>) | 从最后一个 prompt 位置的 hidden 预测"答案签名"（答案内容 token 的平均 hidden），独立辅助头，目标 detach | B |
| 置信门是**控制流**而不是特征变换；决定性对照是开启率相同的随机门 | [设计说明](<gwt_inheritance_research/models/gates.py#L1-L40>)、[ConfidenceGate](<gwt_inheritance_research/models/gates.py#L49-L120>)、[RandomGate](<gwt_inheritance_research/models/gates.py#L122-L170>) | 无标签的自预测误差或首 token 熵最高的那部分题，升级到更多路由步数；随机门升级同样数量的题 | C |
| 两级概念：单元必须联合重复才成组 | [TwoLevelSpace](<gwt_inheritance_research/models/concept_variants.py#L220-L394>) | 不迁移：Adhara 单元池里没有读取"单元组"的消费者 | — |
| 自模型 / 能动性：预测 Δz 与实际 Δz 的余弦 | [agency_score](<gwt_inheritance_research/models/self_model.py#L105-L120>) | 不迁移：SRG 没有动作潜状态；其报告的方法（查表/均值预测器基线、打乱对照、配对多种子）用在 B | — |
| 全局误差不能直接当每个单元的因果信用 | [AttentionCredit 失败记录](<gwt_mvp/models/competition.py#L207-L228>) | A 中惊奇按"路由到该 token 的单元"均匀归因，不声称定位了责任单元 | A 的边界 |
| 概念移植：没有消费者读取概念时，移植不改变行为 | [transplant02](<gwt_inheritance_research/research/inheritance/runs/concept_transplant02/result.json>) | 因此不搬概念库本身；三个机制都接在影响 CE 的路径上（路由、损失、步数） | 设计原则 |

### 13.2 课程：规则而不是查表

五条规则定义在 20 个符号词上，16 个进训练，4 个只在 `symbol` 划分出现：

- `swap a b -> b a`、`rev a b c -> c b a`：位置规则；
- `low a b ->` 隐藏线性序里较低的一个：全序要从训练对里归纳出来；
- `same a b -> yes/no`：训练集里 yes 只来自 8 个相等对（各重复 15 次），用平衡正确率
  计分，"全答 no"得 0.5；
- `mix a b ->` 任意查表：没有规则可学，留出组合按构造不可学，作**泄漏对照**。

每个 seed 重新洗牌全序、`mix` 表和划分。划分按规则独立抽取：`train` 1,164 题；
`combo` 404 题，是见过符号的未见组合（swap / low / mix 各 60，rev 96，same 128）；
`symbol` 52 题，只用从未见过的符号（swap 12、rev 24、same 16）。

校准用开发 seed 101/102（1500 步，`plain` 臂；只用来定任务和超参，不进结果）：
swap / rev 的留出组合接近饱和（0.99–1.00）；`low` 为 0.78 / 0.83，`same` 为
0.55 / 0.45，这两条规则在 1500 步时**没有学满**，机制才有可争取的空间；`mix` 留出
0.033，等于机会水平，泄漏对照成立；`symbol` 划分在地板附近，但它是按构造的 OOV
（见 13.8），不能读成"没有抽象"。所以主指标定为 `combo` 上 low 与 same 的等权平均
（下文记作 open），四条有规则的关系等权平均作次指标（记作 ruled）。

### 13.3 三个实验的共同约定

- B、C 的模型 99,470 参数（非嵌入 78,030），d_model 64，`n_steps` 2，单页 16 个 rank-4
  单元。A 为了留出生长空间改用 8 个 rank-8 单元的小池（`top_k_units` 3，最多 8 页）：
  `none` 臂 99,342 参数且不生长；四个生长臂在第 500 / 1000 步各分裂 4 / 2 个父单元，
  结束时都是 14 个活跃单元、112,782 参数。
- 每臂 1,500 步、batch 32、lr 3e-3：624,000 padded positions、约 13.5 万监督 token，
  同一实验内逐臂相同；A 的生长臂多出的单元参数另计。
- 同一 seed 的各臂从同一个初始模型、同一条 batch 序列出发，每步恰好一次前向。
- 每个实验在运行前写死门槛：`train_learning`（四条规则训练宏平均 ≥ 0.8）、
  `leakage_control`（`mix` 的 `combo` 正确率 ≤ 0.2）；门槛不过就不解释机制。
- 独立单位是 seed（每个实验 8 个），统计是逐 seed 配对差；题和规则不是独立样本。
- 独占输出目录，结束时核对源码清单哈希；cold-eval 在独立进程里重新加载三份 portable
  文件并重评全部题目。

### 13.4 运行、设备与核验

正式运行全部在 **CPU** 上完成，用的是用户 XPU 环境里的同一个解释器
（`D:\MiniMind MoE\xpu-venv`，`--device cpu`，每进程 2 线程），没有改动该环境。原因：
这个 10 万参数量级的 SRG 在 XPU 上更慢——预热后约 120 ms/步，CPU 两线程约 49 ms/步
（同一 seed 同一臂的全程，含评测与冷启：`plain` 臂 XPU 418 s、CPU 174 s）；而且新张量
形状的首次 XPU 运行会触发约 11 分钟的 SYCL/oneDNN JIT 编译。XPU 只留一次交叉核对。

| 实验 | seeds | 汇总 | 审计（最终版审计器） |
|---|---|---|---|
| B 假设→验证 | 71–78 | [a](<work/gwt_cpu_hypothesis_pilot_a_20261226/summary.json>)、[b](<work/gwt_cpu_hypothesis_pilot_b_20261226/summary.json>)、[八 seed 合并](<work/gwt_cpu_hypothesis_eightseed_20261226_summary.json>) | [416](<work/gwt_cpu_hypothesis_pilot_a_20261226_audit.json>) + [416](<work/gwt_cpu_hypothesis_pilot_b_20261226_audit.json>) 项通过，0 失败 |
| C 置信门 | 81–88 | [汇总](<work/gwt_cpu_gate_pilot_20261226/summary.json>) | [1,012](<work/gwt_cpu_gate_pilot_20261226_audit.json>) 项通过，0 失败 |
| A 惊奇锻造 | 91–98 | [a](<work/gwt_cpu_forge_pilot_a_20261226/summary.json>)、[b](<work/gwt_cpu_forge_pilot_b_20261226/summary.json>)、[八 seed 合并](<work/gwt_cpu_forge_eightseed_20261226_summary.json>) | [484](<work/gwt_cpu_forge_pilot_a_20261226_audit.json>) 项通过；[b](<work/gwt_cpu_forge_pilot_b_20261226_audit.json>) 483 项通过、**1 项失败**（seed 95 的 `criteria_differ` 门槛，见 13.5） |
| XPU 交叉核对 | 101（开发 seed） | [汇总](<work/gwt_xpu_hypothesis_crosscheck_20261226/summary.json>) | [107](<work/gwt_xpu_hypothesis_crosscheck_20261226_audit.json>) 项通过，0 失败 |

- 源码在正式运行期间冻结；五个进程结束时源码清单哈希全部一致（`source_unchanged`）。
  B / C / A 的墙钟时间约 30 / 10 / 36 分钟（五个进程并行）。84 次 cold-eval 全部通过
  （正式 80 次 + XPU 交叉核对 4 次）：冷启进程都与训练进程不同；B、A 与 XPU 的 76 次
  重载后回答与训练进程内一致、NLL 最大差为 0；C 的 8 次里两个深度的回答、惊奇读数和
  整张门控表逐项相等。
- 审计器只读、只用标准库：重建课程、检查留出组合没有被训练、从保存的逐题记录重算每张
  表、核对预算相等、三份 portable 文件的哈希，并重新生成门控的升级集合。审计文件写在
  被审计的运行之外。
- **XPU 交叉核对说明的是"管线一致"，不是"数值一致"。** 同一个开发 seed 101 在 XPU 与
  CPU 上训练出的模型不同：`plain` 臂 open 正确率 0.752 对 0.669，`shuffled` 臂 0.696 对
  0.927，`hypothesis` 臂 0.713 对 0.738。设备间差异与 seed 间差异同量级（正式 8 个 seed
  的 `plain` 臂 sd 0.058）。所以单 seed 的臂间差不可解读，正式结论只用 8 seed 配对统计。
- 开发与冒烟目录（`work/gwt_cpu_*_dev*`、`work/gwt_cpu_*_smoke*`）是调试证据，保留但
  不纳入结果；其中若干因中途修改源码而没有 `summary.json`。
- 审计器在正式运行之后改过四处（进行中的种子目录、没有假设字段的 `plain` 臂、门控
  升级集合的重生成、父单元按集合而不是按顺序比较），上表是最终版本的结果。审计器不在
  源码清单内，正式运行的哈希核对不受影响。
- 最终 CPU 全套回归 **282 passed、0 failed**，1 条系统 anyio 弃用警告，432 秒（项目
  `.venv`；用户的 XPU 环境里没有 pytest，未在其中跑测试）。新增 25 条测试覆盖课程与
  划分、因果性、签名与错配配对、门控决策与计数匹配、锻造生长与计数匹配，以及三个
  实验连同审计器的端到端小样本运行。

### 13.5 结果 A：惊奇锻造——生长本身和选父规则都没有差别

A 把 Adhara 自己的单元生长（SSE：忙碌的父单元沿方差轴一分为二）换成 Eden 的规则：
按"路由到答案 token 的单元累计的惊奇"选父单元，并朝"惊奇加权的路由状态"方向切开。
所有生长臂用同一个生长时刻表（第 500 / 1000 步），每个事件新增同样多的单元。

8 个 seed 等权平均（`combo`）：

| 臂 | 活跃单元 | 参数 | open 正确率 | ruled 正确率 | low | same | open 答案 NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| none（不生长） | 8 | 99,342 | 0.7258 | 0.8596 | 0.8396 | 0.6120 | 0.3473 |
| variance（Adhara 规则） | 14 | 112,782 | 0.7242 | 0.8576 | 0.8646 | 0.5839 | 0.3102 |
| surprise（Eden 规则） | 14 | 112,782 | 0.7227 | 0.8607 | 0.8479 | 0.5974 | 0.3436 |
| surprise_axis（同父，方差方向） | 14 | 112,782 | 0.7346 | 0.8640 | 0.8417 | 0.6276 | 0.3610 |
| random（随机同数） | 14 | 112,782 | 0.7234 | 0.8590 | 0.8438 | 0.6031 | 0.3250 |

open 正确率的逐 seed 配对差：

| 对比 | 均值 | sd | t | 正 / 负 |
|---|---:|---:|---:|---|
| surprise − random（主对比） | −0.0008 | 0.055 | −0.04 | 3 / 5 |
| surprise − variance | −0.0016 | 0.054 | −0.08 | 4 / 3 |
| surprise − surprise_axis | −0.012 | 0.048 | −0.71 | 4 / 4 |
| random − none | −0.0023 | 0.069 | −0.10 | 5 / 3 |

- **生长没有带来可测的收益**：随机选父比不生长只差 −0.002（t = −0.10），尽管多了 6 个
  单元、13,440 个参数。
- **惊奇选父不比随机选父好**（−0.0008，t = −0.04），也不比 Adhara 自己的方差规则好
  （−0.002，t = −0.08）；朝"惊奇签名"方向切与沿方差轴切之间同样没有差别（−0.012，
  t = −0.71）。所有对比的 |均值| ≤ 0.012，都在噪声内。
- 惊奇信号本身存在：训练结束时累计惊奇最集中的 4 个单元承担约 72% 的惊奇，而命中最多
  的 4 个单元只承担约 50% 的命中；逐单元的惊奇量与命中数的相关是 0.65，所以惊奇有
  超出使用量的集中度，但一大半仍是"用得多"。第二次事件只剩 2 个可分裂的父单元，所有
  臂把它们全部裂开，"选哪个"只在第一次事件起作用。
- **一个预声明门槛没过**：seed 95 上方差与惊奇两种准则选出了同一组父单元（只是顺序
  不同），`criteria_differ` 为假，审计因此记 1 项失败。按事先约定，A 不对"惊奇选父
  是否优于方差选父"下定论。去掉 seed 95 的 7 个 seed 上，surprise − random 为 +0.004
  （t = 0.18），surprise − variance 为 +0.0003（t = 0.01），读数不变。

读法：在这个规模下，往哪里长、沿哪个方向长，对留出组合的正确率都没有影响；"只在
惊奇处锻造"没有显示出超过随机生长的收益。

### 13.6 结果 B：假设→验证——假设里有信息，但作训练信号和验证器都无益

B 问两件事：让模型读到问题、还没写出答案时先预测"答案长什么样"（答案签名），是否
帮助它答得更好；这个预测能否用来验证候选答案。四臂是一条信息阶梯：除 `plain` 外
都加同一个辅助损失（权重 1.0），只是预测目标不同。

8 个 seed 等权平均（`combo`）：

| 臂 | 辅助目标 | open 正确率 | ruled 正确率 | low | same | open 答案 NLL |
|---|---|---:|---:|---:|---:|---:|
| plain | 无 | 0.6919 | 0.8438 | 0.8625 | 0.5214 | 0.2874 |
| mean | 批内平均签名（不含本题信息） | 0.7224 | 0.8579 | 0.8625 | 0.5823 | 0.2811 |
| shuffled | 另一道题的答案 | 0.7339 | 0.8656 | 0.8812 | 0.5865 | 0.2462 |
| hypothesis | 本题自己的答案 | 0.7229 | 0.8583 | 0.8583 | 0.5875 | 0.2924 |

主指标 open 正确率的逐 seed 配对差：

| 对比 | 均值 | sd | t | 正 / 负 |
|---|---:|---:|---:|---|
| hypothesis − plain | +0.031 | 0.105 | 0.83 | 6 / 2 |
| mean − plain | +0.031 | 0.107 | 0.80 | 3 / 5 |
| shuffled − plain | +0.042 | 0.080 | 1.48 | 4 / 4 |
| hypothesis − shuffled | −0.011 | 0.131 | −0.24 | 3 / 5 |
| hypothesis − mean | +0.0005 | 0.084 | 0.02 | 5 / 3 |

- **阶梯没有爬升。** 三个辅助臂都比 `plain` 名义上高 3–4 个百分点，都在噪声内
  （t ≤ 1.5），彼此也无法区分；名义上最高的反而是目标完全错配的 `shuffled` 臂。差额
  集中在 `same`：留出的相等对上答 yes 的比例从 `plain` 的 6.2% 升到 20–22%，由少数
  seed 拉动，方向并不一致；`low` 没有变化。按事先写下的判据，收益若不随目标的信息量
  上升，就不能记在"本题假设"头上。
- **假设里确实有本题的信息，但远不足以用来验证。** 评测时把假设当验证器：在一道题
  的完整候选集（swap 2 个、rev 6 个、same 2 个、low 16 个）里挑"实现签名与假设最接近"
  的候选。`combo` 四规则宏平均：hypothesis 臂 53.9%，机会水平 30.7%，常数签名验证器
  30.0%，`shuffled` 臂的验证器 37.4%。两个预声明门槛 `hypothesis_beats_mean`、
  `hypothesis_beats_shuffled` 在 8 个 seed 上都过；但同一批模型贪心解码是 85.8%
  （低 32.0 个百分点，8/8），按 NLL 挑选是 86.2%。
- 辅助损失（前 20 步 0.27–0.29）在末 150 步降到 mean 0.007、hypothesis 0.034、
  shuffled 0.089。假设头能把自己的答案签名拟合到余弦 0.965，这点信息量没有传导到
  答案上。

读法：在这个规模下，"先预测再作答"这个辅助目标起到的作用，和一个任意辅助目标没有
区别，而且谁都不可靠。Eden 式的自上而下预测要成为"验证"，预测精度需要远高于这里。

### 13.7 结果 C：置信门——不可判，因为没有可升级的空间

C 每个 seed 只训练一个"两种深度都见过"的模型（1,500 步）。评测时每题先以深度 1
出草稿，再以深度 2 出深答；门决定哪些题采用深答。升级比例是该划分自身读数的分位数，
真实门与随机门升级的题数逐 seed 相同（审计器用保存的读数重新生成了升级集合）。

8 个 seed 的 `combo` 四规则宏平均正确率：

| 策略 | 正确率 |
|---|---:|
| 只用深度 1（草稿） | 0.8877 |
| 只用深度 2 | 0.8824 |
| 逐题取较好者（需要标签，仅作上界） | 0.8984 |
| 自预测误差门，升级 25% / 50% / 75% | 0.8827 / 0.8827 / 0.8827 |
| 首 token 熵门，升级 25% / 50% / 75% | 0.8831 / 0.8827 / 0.8827 |
| 随机门，升级 25% / 50% / 75% | 0.8860 / 0.8808 / 0.8846 |

- 两种深度的回答按规则平均只在 **2.47%** 的题上不同。预声明的 `depth_room` 门槛
  （≥ 5%）在 8 个 seed 上全部不过，所以按事先约定，C **不判定门有益还是无益**。
- 无标签的信号是真的：答错的草稿自预测误差更高，差 **+0.187**（8/8 seed，t = 13.9）。
  把 8 个 seed 的 2,752 道有规则的 `combo` 题合起来看，两深度回答不同的 151 题里有
  146 题（96.7%）、答错的草稿 462 题里有 397 题（85.9%）落在自预测误差最高的 25% 里。
- 但"多想一步"修不好题：深度 2 修好 27 道草稿答错的题，同时把 21 道原本答对的改错
  （净 +6 题）。所以真实门的得分与"全用深度 2"只差 0.0003；真实门 − 随机门 **+0.002**
  （sd 0.010，t = 0.53，2 正 4 负 2 平），真实门 − 只用深度 1 −0.005（t = −0.89）。

读法：按 Eden 自己的判据（真实门必须赢过等开启率的随机门），这里没有可赢的余地——
被切换的两条路行为几乎相同。"门是控制流而不是特征变换"这条规律有一个前提：两条
分支的行为必须不同。在本规模下，多一次路由迭代不是一种更强的工具。

### 13.8 证据边界

- 任务与规模：五条合成符号规则，10 万参数，1,500 步。结论只在本协议下成立——"没有
  看到可复现的收益"，不是"这些机制在更大规模或自然语言上无用"。
- 检出力：每个实验 8 个 seed。主指标 open 正确率的配对差 sd 为 0.05–0.13，A、B 主对比
  的 95% 置信区间半宽约 0.05–0.09；更小的真实效应本轮既无法排除，也无法声称。
- 设备噪声与 seed 噪声同量级：同一 seed 在 XPU 与 CPU 上最多相差 0.23（13.4）。开发
  seed 101/102 上辅助臂看似大幅领先 `plain`（+7 到 +26 个百分点），到 8 个正式 seed
  缩到 +3 到 +4 个百分点且不显著。这正是不能拿开发 seed 下结论的原因。
- `symbol` 划分按构造是 OOV：tokenizer 只在训练文本上训练 byte-BPE，4 个未见符号不是
  单个 token。它测的是未见字节序列的稳健性，**不能读成"模型没有形成符号抽象"**；
  符号层面的抽象本轮没有被测到。当时写的办法是"让未见符号进词表但不进训练例"，
  第四轮发现这还不够（符号在提示和答案里是两个 token，见 14.1），改用括号格式重测。
- B 的验证器在完整候选集里挑选，真实解码没有这个候选集。`hypothesis_beats_mean`、
  `hypothesis_beats_shuffled` 两个门槛说明的是"签名里有信息"，不是"验证有用"。
- C 的两条深度行为几乎相同，所以结论是"无处可用"，不是"门的逻辑错了"。换一个深答
  明显更好的模型或任务之后需要重测。
- A 的生长臂比 `none` 多 13,440 个单元参数（112,782 对 99,342），生长臂对 `none` 的差
  不纯是"选哪个单元"的差；机制之间的比较（surprise 对 variance / surprise_axis /
  random）才是同参数、同生长数量的比较。惊奇按"路由到该 token 的单元"均匀归因，不是
  因果信用。`criteria_differ` 门槛在 seed 95 没过（13.5）。
- 审计器不加载模型、不重跑 optimizer，只重算保存的逐题记录并核对产物一致。审计通过
  说明记录彼此一致，不说明机制有效。审计器在正式运行之后修改过四处（13.4）。
- 未做：多代生长、遗忘 / 合并、两级概念、概念库的消费者。按 transplant02 的教训，
  没有消费者时搬概念库本身不会改变行为。

### 13.9 结论

| 实验 | 搬来的机制 | 结论 | 依据 |
|---|---|---|---|
| A | 只在惊奇处锻造单元（SSE 选父 + 签名方向） | **无益** | 惊奇选父 − 随机选父 −0.0008（t = −0.04）；生长 − 不生长 −0.002；一个预声明门槛在 1/8 seed 没过 |
| B | 自上而下预测答案签名，并用它验证 | **无益**（作训练信号和验证器）；假设里有信息 | 信息阶梯不爬升：三个辅助臂都是 +3 到 +4 个百分点、彼此无差别；验证器 53.9% 对贪心 85.8% |
| C | 置信门升级思考深度 | **不可判** | `depth_room` 门槛 8/8 不过；无标签信号真实（+0.187），但深度 2 修好 27 题、改错 21 题 |

对本轮两个焦点问题的回答：

1. **抽象思维的形成**。模型确实在学一部分规则而不是背表：`mix` 的留出组合停在机会
   水平（0.05–0.07，机会 0.0625），而 swap / rev 的留出组合接近 100%，`low` 也有
   84–88%——隐藏的全序基本被归纳出来了。但**"相同"这个关系没有被抽象出来**：训练里
   的 8 个相等对答 yes 的比例是 100%，留出的相等对只有 6.2%（`plain` 臂），模型把它们
   逐个记住，遇到新的相等对仍答 no。三个机制都没有改变这一点：三个辅助臂是 20–22%，
   A 的五个臂（包括不生长的 `none`）在 20–30% 之间，臂与臂的差都在噪声内。符号层面
   的抽象本轮没有被测到。
2. **提问→思考→验证**。三个环节里只有"提问"和"思考"（普通前向）在起作用。"先形成
   假设"（B）作为辅助目标，和一个任意辅助目标没有差别；"多想一步"（C）修不好错题。
   所以"验证"无从发挥：假设签名里的信息量（候选集内 54%，机会 31%）远不足以在候选
   之间做裁决，而模型直接解码就已经有 86%。

真正可借鉴的是 Eden 的**对照方法**，而不是这三个机制本身：等开启率的随机门、信息
阶梯、常数预测器基线、按构造不可学的泄漏对照、配对多种子。没有这些，两个开发 seed
会把 B 读成"假设臂 +7 到 +26 个百分点"的大幅收益。

顺带确认了一个信号：**无标签的自预测误差能识别答错的草稿**（+0.187，8/8 seed）。它
在本轮只接到"升级深度"这一处无用之地；若要使用，应接到一条行为确实不同的分支上
（例如弃答、重采样或多候选一致性），那是另一轮实验。

下一步若继续，优先级是：(1) 先造出一条"深答明显不同于草稿"的分支，再测置信门；
(2) 用进词表但不进训练例的符号测符号抽象；(3) 让"相同"这类需要比较两个参数的规则
变得可学，再看机制是否有差别；(4) 在此之前不把这三个机制接入默认 trainer。

## 14. 第四轮：规则是否符号无关、"相同"为何学不成、有空间的置信门

日期：2026-12-26 晚至 27 凌晨。这一轮接 §13 留下的三个问题，各做一个实验：

| 实验 | 问题 | 做法 | seeds |
|---|---|---|---|
| D 符号迁移 | 学到的规则是否依赖训练符号本身？ | 括号格式课程；把一道题的所有参数改名为携带构造 embedding 的新符号 | 131–138 |
| E 相同关系 | "相同"为什么被逐对记住？ | 8 个 对 24 个不同的训练相等对 × 1500 对 4500 步 | 111–126 |
| C2 置信门 | 给门一个"深答不同于草稿"的分支 | 草稿 = A 的 `none` 模型，分支 = 同一世界另外 4 个模型的多数 | 91–98（复用 A） |

实现：[共享模块](<scripts/gwt_round4_common.py>)、[符号迁移](<scripts/bench_gwt_symbol_transfer.py>)、
[相同关系](<scripts/bench_gwt_identity.py>)、[表决门](<scripts/bench_gwt_gate_panel.py>)、
[审计器](<scripts/audit_gwt_round4.py>)、[测试](<tests/test_gwt_round4.py>)。第三轮的源码没有改动。

### 14.1 两个先于实验的发现

- **§13 的 `symbol` 划分在原理上测不到符号抽象。** 提示里的符号是带空格的 token（` nava`），
  答案里是不带空格的 token（`nava`），两者是两个互不相关的 embedding。一个从未见过的符号，
  其"答案形态"无从得知，`swap` / `rev` 必然答不出——与模型是否抽象无关。要测符号抽象，
  符号必须在提示和答案里是同一个 token，例如 `swap(rima,jale)->jale,rima`。
- **"是否抽象出相同"在种子间是全有或全无的。** 第三轮 B 的 `plain` 臂，8 个 seed 在留出
  相等对上的 yes-recall 依次是 0.12 / 0 / 0.38 / 0 / 0 / 0 / 0 / 0；开发 seed 101/102 是
  0.00 / 0.88。均值 6% 把"少数 seed 学会了、多数没学会"读成了"完全没学会"。所以 E 用
  16 个 seed，并同时报告"学会的 seed 数"。

### 14.2 D：符号迁移

课程与 §13 相同，只改写法：`swap(a,b)->b,a`、`rev(a,b,c)->c,b,a`、`same(a,b)->yes`。每个
seed 训练一个 plain 模型（1500 步，预算与 §13 的 B 相同）。评测时把一道 `combo` 题的
**所有**参数改名为新符号：从未在训练文本里出现过的 token id，携带一个构造出来的、从未
训练过的 embedding。然后在该题的完整候选集里选 NLL 最低的候选。`low` 与 `mix` 不测：
它们的答案需要关于符号本身的知识。

| 构造 | 含义 |
|---|---|
| copy | 该行参数自己的 embedding。仪器对照：改名必须逐行复现不改名时的选择，否则说明模型在 embedding 表之外读了 token id |
| random_init | 初始化分布 N(0, 0.02²)，约为训练后范数的十分之一 |
| random_norm | 随机方向，缩放到训练后符号 embedding 的平均范数 |
| span | 四个训练符号 embedding 的平均，缩放到同一范数（落在训练符号张成的空间里） |

事先写下的判据：`random_norm` 与 `span` 下都 ≥ 0.90 记为"符号抽象"；两者都落到机会水平
记为"依赖符号"。门槛：copy 对照逐行精确、训练关系学会、`mix` 留出 ≤ 0.2、`swap` / `rev`
在见过的符号上 ≥ 0.95。

### 14.3 E：相同关系——多样性 × 步数

| | mid：1500 步 | final：4500 步 |
|---|---|---|
| narrow：8 个不同训练相等对 | | |
| wide：24 个不同训练相等对 | | |

- `narrow` 就是 §13 的课程：8 个相等对各重复 15 次，共 120 道 yes 题。
- `wide` 把 `same` 规则的符号扩到 32 个：24 个相等对各重复 5 次，同样是 120 道 yes 题；
  no 题也从 32 个符号里抽，训练 / 留出各 120 道，数量不变。其余四条规则逐题不变。留出
  的 8 个相等对在两种课程里都没有进训练。
- 两个课程的模型都给 512 行 embedding，参数量相同（110,798），臂与臂只差在数据上。
- mid 检查点在 final 的训练轨迹内部取出（恢复 RNG 状态后继续），所以 1500 步与 4500 步
  是同一条轨迹。
- 读数是留出相等对的 yes-recall 和 no-recall：全答 no 的模型平衡正确率是 0.5，什么都没学到。

### 14.4 C2：置信门 + 同世界表决分支

§13 的 C 不可判，是因为"深度 2"几乎不改变回答。这里换一个确实会改变回答、而且更贵的
分支：同一 seed 世界里 A 实验另外四个长到 14 个单元的模型（112,782 参数）做多数表决，
平局保留草稿。草稿是同一世界的 `none` 模型（99,342 参数）。五个模型都在本实验的进程里
从三份 portable 文件重新加载并重新解码，所以这次运行本身就是对第三轮 checkpoint 的
冷启复核。

门与 §13 相同：草稿路径上的自预测误差、首个答案分布的熵；升级比例是划分自身读数的
分位数；随机门升级同样数量的题。主读数事先声明为**三种预算（25 / 50 / 75%）平均**的
"自预测误差真实门 − 随机门"，不事后挑预算。门槛 `branch_room`：一个完美的门至少能
赚 0.02（逐 seed 判定）。

### 14.5 运行与核验

正式运行全部在 **CPU** 上完成，用的还是用户 XPU 环境里的解释器（`--device cpu`，每进程
2 线程），没有改动该环境；原因见 13.4。源码在正式运行期间冻结，进程结束时源码清单哈希
一致（`source_unchanged`）。

| 实验 | seeds | 墙钟 | 汇总 | 审计 |
|---|---|---|---|---|
| D 符号迁移 | 131–138 | 两个进程 33 分钟，每 seed 约 8 分钟 | [a](<work/gwt_cpu_symbol_pilot_a_20261226/summary.json>)、[b](<work/gwt_cpu_symbol_pilot_b_20261226/summary.json>)、[八 seed 合并](<work/gwt_cpu_symbol_merged_20261226_summary.json>) | [208](<work/gwt_cpu_symbol_pilot_a_20261226_audit.json>) + [208](<work/gwt_cpu_symbol_pilot_b_20261226_audit.json>) 项通过，0 失败 |
| E 相同关系 | 111–126 | 四个进程 94 分钟，每 seed 约 24 分钟 | [a](<work/gwt_cpu_identity_pilot_a_20261226/summary.json>)、[b](<work/gwt_cpu_identity_pilot_b_20261226/summary.json>)、[c](<work/gwt_cpu_identity_pilot_c_20261226/summary.json>)、[d](<work/gwt_cpu_identity_pilot_d_20261226/summary.json>)、[十六 seed 合并](<work/gwt_cpu_identity_merged_20261226_summary.json>) | [532](<work/gwt_cpu_identity_pilot_a_20261226_audit.json>) + [532](<work/gwt_cpu_identity_pilot_b_20261226_audit.json>) + [533](<work/gwt_cpu_identity_pilot_c_20261226_audit.json>) + [531](<work/gwt_cpu_identity_pilot_d_20261226_audit.json>) 项通过，**4 项失败**（都是 1500 步臂的 `train_same_fit` 门槛，见 14.7） |
| C2 置信门 | 91–98（复用 A） | 2 分钟，每 seed 约 14 秒 | [汇总](<work/gwt_cpu_gate_panel_pilot_20261226/summary.json>) | [320](<work/gwt_cpu_gate_panel_pilot_20261226_audit.json>) 项通过，**2 项失败**（seed 93、98 的 `branch_room` 门槛，见 14.8） |

- cold-eval 在独立进程里重新加载三份 portable 文件并重评：D 的 8 个 seed 里，回答、强制
  选择和四种构造下的迁移选择逐项相同；E 的 64 个臂检查点（16 seed × 4 臂）重载后回答逐条
  相同，NLL 最大差为 0。C2 不训练，它本身就是第三轮 40 个 checkpoint 的一次冷启复核。
- 审计器（[audit_gwt_round4.py](<scripts/audit_gwt_round4.py>)）只读、只用标准库：重建
  课程并检查留出的组合没有被训练，从保存的逐题记录重算每张表，核对预算相等和三份
  portable 文件的哈希，并重新生成门控的升级集合。审计文件写在被审计的运行之外。审计通过
  说明记录彼此一致，不说明机制有效。
- 开发探针与冒烟目录（`work/gwt_cpu_*_smoke_20261226`、`work/dev/probe_*.py` 及其日志）
  是调试与事后探索的证据，保留但不算进预声明的结果；14.6 的插值表来自其中的
  `probe_region.py`，文中已标明是事后探索。
- 最终 CPU 全套回归（提交前、无并行任务）**332 passed、0 failed**，1 条系统 anyio 弃用
  警告，1,236 秒（项目 `.venv`）；此前与正式运行并行的一轮为 300 passed、0 failed。新增
  50 条测试（相对第三轮的 282 条）：第三轮与第四轮实验的协议、copy 对照在未训练模型上
  逐行精确、新符号向量的尺度、wide 课程等参数量、中点评测不移动轨迹、表决门的计数匹配
  与上界、实验连同审计器的端到端小样本运行，以及 §15.2 的 32 条隔离守护测试。

### 14.6 结果 D：符号迁移——规则跟着 embedding 的区域走

8 个 seed 的四个门槛全部通过（copy 对照逐行精确、训练关系学会、`mix` 留出 ≤ 0.2、
`swap` / `rev` 在见过的符号上 ≥ 0.95）。模型 98,382 参数，每个 seed 约 8 分钟。

见过的符号（`combo` 留出题，完整候选集内强制选择，8 seed 平均）：`swap` 1.000、`rev`
1.000、`low` 0.873、`same` 0.578（yes 0.203 / no 0.952）、`mix` 0.075。

把一道题的**全部**参数换成新符号之后的正确率（机会水平：`swap` 0.5、`rev` 0.167、
`same` 0.5）：

| 新符号的 embedding | swap | rev | same（yes / no） |
|---|---:|---:|---|
| copy：该行参数自己的 embedding（仪器对照） | 1.000 | 1.000 | 0.578（0.203 / 0.952） |
| random_init：初始化分布，范数约为训练后的十分之一 | 0.573 | 0.246 | 0.590（0.281 / 0.898） |
| random_norm：随机方向，训练后的范数 | 0.646 | 0.369 | 0.577（0.312 / 0.842） |
| span：四个训练符号 embedding 的平均，同一范数 | 0.992 | 0.940 | 0.748（0.547 / 0.950） |

新符号 − 见过的符号的逐 seed 配对差：

| 对比 | 均值 | sd | t | 正 / 负 |
|---|---:|---:|---:|---|
| swap：span − 见过 | −0.008 | 0.024 | −1.00 | 0 / 1（7 平） |
| swap：random_norm − 见过 | −0.354 | 0.105 | −9.55 | 0 / 8 |
| rev：span − 见过 | −0.060 | 0.073 | −2.31 | 0 / 6（2 平） |
| rev：random_norm − 见过 | −0.632 | 0.206 | −8.67 | 0 / 8 |
| same：span − 见过 | **+0.171** | 0.111 | 4.33 | 8 / 0 |
| same：random_norm − 见过 | −0.0005 | 0.164 | −0.01 | 5 / 3 |

- **事先写下的判据两头都没落。** `span` 下接近满分，所以规则**不是逐符号记住的**；
  `random_norm` 下只有 0.65 / 0.37，所以也**不是对任意新符号都成立的抽象**。
  "符号抽象"（两种构造都 ≥ 0.90）在三条规则上都是否。
- 逐 seed：`swap` / span 是 1.00 1.00 0.93 1.00 1.00 1.00 1.00 1.00；`rev` / span 是 0.99
  0.99 0.79 0.95 0.89 1.00 1.00 0.92；`swap` / random_norm 是 0.63 0.57 0.48 0.67 0.57 0.80
  0.75 0.70；`rev` / random_norm 是 0.31 0.21 0.12 0.44 0.20 0.74 0.56 0.36。两个参数的
  `swap` 比三个参数的 `rev` 更耐得住离群。
- 错误的样子（事后统计，来自保存的逐题记录）：`rev` 在 random_norm 下答对 0.368，照抄
  输入 0.151（机会水平 0.167），其余 0.480 落在别的排列上（机会水平 0.667）。模型没有
  把离群符号当成"不可读"而退回照抄；规则仍在起作用，只是精度随距离下降。
- **注：`same` 列的准确率与 `E` 一样指平衡正确率** `(yes-recall + no-recall) / 2`
  （`same` 在训练集里 120 题 yes、120 题 no，在 `combo` 里只有 8 题 yes、120 题 no，直接算
  逐题命中率会让"全答 no"拿到 0.94，所以必须看平衡正确率或两个召回分开看）。
- **`same` 在新符号上的平衡正确率更高（span：+0.171，8/8），但它不是泛化得更好，而是
  "记忆被冲淡"（事后探针，见下）。**

事后探索（没有事先声明，只作解释，不作结论）：把新符号的 embedding 从 span 逐点插值到
random_norm（范数不变）。`swap` 和 `rev` 的准确率随新 embedding 离开训练符号的区域而
逐点下降；`same` 在前三点持平，之后下降：

| 新 embedding 与最近训练符号的平均余弦 | swap | rev | same |
|---|---:|---:|---:|
| 0.72（即 span） | 0.992 | 0.940 | 0.748 |
| 0.68 | 0.981 | 0.930 | 0.743 |
| 0.53 | 0.960 | 0.908 | 0.747 |
| 0.32 | 0.910 | 0.665 | 0.662 |
| 0.20（即 random_norm） | 0.646 | 0.368 | 0.577 |

16 个训练符号两两之间的平均余弦只有 0.08（范数约 1.45）：span 向量落在它们中间，随机
方向与它们的质心方向余弦约为 0。插值的两个端点在 8 个 seed 上逐个复现了正式运行的两个
变体。脚本是 [probe_region.py](<work/dev/probe_region.py>)，输出在
[probe_region.log](<work/dev/probe_region.log>)。

**事后探针：模型背的是"哪个向量"，不是"哪两个符号"（解释 `same` 的反差）。** 把每个
seed 的 8 个训练相等对和 8 个留出相等对分别放到新 token id 上（贪心比较 `yes` / `no` 的
NLL），三种向量设置下的 yes 率：

| 相等对的来源 | 原 token、原向量 | 新 token id、原向量（copy） | 新 token id、span 向量 |
|---|---:|---:|---:|
| 训练里背过的 8 个相等对 | 1.000 | 1.000 | **0.562** |
| 没见过的 8 个相等对 | 0.203 | 0.203 | **0.562** |

- 只换 token id、保留原向量，结果逐位不变（训练对 1.00，留出对 0.203）：模型不是按 token
  id 或字符串背的，是按 **embedding 向量**认的。
- 换成 span 向量之后，**训练过的相等对和没见过的相等对在每个 seed 上的 yes 率逐位相等**
  （八个 seed 都是 `1.00 / 0.625 / 0.625 / 0.125 / 0.25 / 1.00 / 0.375 / 0.50`）。背过的
  正向记忆从 1.000 掉到 0.562，没见过的负向偏置（0.203）升到同一个数：模型给的不再是
  "这一对背过没有"，而是"这个向量离它熟悉的那个训练向量有多近"的整体倾向。
- 课程里"只出现在 no 题"的 8 个符号确实带着逐符号的负向偏置：在原 token 下，`combo` 里
  两个参数都来自这 8 个符号的不等对，误报 yes 的比例只有 **0.4%**（225 题里 1 题），而
  两个参数都来自"有过 yes 题的 8 个符号"的不等对，误报 yes 是 **12.2%**（230 题里 28
  题）。新向量把这份逐符号负向偏置和逐对正向记忆一起冲淡了，两边抵消后平衡正确率反而
  升高。


读法：模型学到的规则是 embedding 空间上的一个平滑函数。它能在训练符号张成的区域里
**插值**——新符号只要落在这个区域里，规则照样能用；但不**外推**到区域之外。一个随机
初始化的新符号要被当作"符号"使用，它的 embedding 得先被训练进这个区域。所以这里的
抽象是对一片连续区域的抽象，不是对离散变量的绑定。

### 14.7 结果 E：相同关系——多样性有帮助，但没有学成

16 个 seed，四条臂。留出相等对的读数（8 对，步长 0.125）：

| 臂 | yes-recall | no-recall | 平衡正确率 | `low` | 学会的 seed（yes ≥ 0.75 且 no ≥ 0.90） |
|---|---:|---:|---:|---:|---:|
| narrow，1500 步 | 0.188 | 0.957 | 0.572 | 0.884 | 1 / 16 |
| wide，1500 步 | 0.422 | 0.912 | 0.667 | 0.863 | 2 / 16 |
| narrow，4500 步 | 0.211 | 0.973 | 0.592 | 0.922 | 2 / 16 |
| wide，4500 步 | **0.469** | 0.910 | 0.689 | 0.921 | 5 / 16 |

- 预声明判据（臂均值 yes ≥ 0.8 且 no ≥ 0.9，记为"抽象出相同"）：**四条臂都是否**。
- 逐 seed 的 yes-recall（narrow / wide，4500 步）：111 0.25 / 0.38、112 0.12 / 0.38、
  113 0.25 / 0.88、114 1.00 / 0.88、115 0.12 / 0.38、116 0.12 / 0.38、117 0.12 / 0.25、
  118 0.00 / 0.62、119 0.00 / 0.75、120 0.00 / 0.25、121 0.00 / 0.12、122 0.25 / 0.75、
  123 0.75 / 0.75、124 0.12 / 0.00、125 0.00 / 0.38、126 0.25 / 0.38。4500 步时两条臂都
  学会的 2 个，只有 wide 学会的 3 个，都没学会的 11 个。

逐 seed 配对差（留出相等对的 yes-recall）：

| 对比 | 均值 | sd | t | 正 / 负 / 平 |
|---|---:|---:|---:|---|
| wide − narrow，4500 步（正式读数） | **+0.258** | 0.260 | 3.97 | 13 / 2 / 1 |
| wide − narrow，1500 步（只作描述） | +0.234 | 0.316 | 2.97 | 9 / 2 / 5 |
| 4500 − 1500，narrow（只作描述） | +0.023 | 0.123 | 0.76 | 4 / 2 / 10 |
| 4500 − 1500，wide（只作描述） | +0.047 | 0.203 | 0.92 | 7 / 4 / 5 |

- **多样性有帮助。** 24 个不同的相等对（各 5 次）比 8 个（各 15 次）的 yes-recall 高
  0.26；平衡正确率（全答 no 的模型是 0.5）高 0.097（sd 0.143，t = 2.72，12 / 4）。代价是
  no-recall 从 0.973 降到 0.910，也就是更多的"误报 yes"。两条臂在 `low` 上相同（0.922 对
  0.921），wide 的四规则宏平均还高 0.024（t = 2.51）。
- **步数没有可测的作用。** 1500 → 4500 在两种课程里都是 +0.02 到 +0.05，t < 1。
- **但没有学成。** 即使是 wide / 4500，均值也只有 0.47，16 个 seed 里 5 个学会。
- **1500 步的臂没有通过门槛。** `train_same_fit`（训练相等对答 yes、不等对答 no 都 ≥
  0.99）在 narrow_mid 的 seed 111、125 和 wide_mid 的 seed 116、123 上没过：1500 步时训练
  里的相等对还没有全部记住（平均 99.2% / 99.0%），4500 步时都是 100%。按约定，涉及中点
  臂的两个对比**不作正式判定**，只作描述；4500 步的 wide − narrow 门槛全过，是正式读数。

事后分析（没有事先声明）：wide 臂一次改了三件事——不同相等对的个数（8 → 24）、每对的
重复次数（15 → 5）、每个留出符号在训练 `same(...)->no` 题里的出现次数（平均 15.2 →
7.9，因为同样多的 no 题摊在 32 个而不是 16 个符号上）。留出符号在训练里只出现在 no 题里，
所以第三件事本身就是 14.6 里那种逐符号"答 no"偏置的强度。两种事后分析法给出不一致的
答案：

- seed 内部：答 yes 的留出符号，训练 no 题比答 no 的少 1.2–1.5 道（wide_final 的 15 个
  "有 yes 也有 no"的 seed 里 11 个方向如此；narrow_final 10 个里 7 个；narrow_mid 没有
  这种关系）。
- 只看 no 题次数在 9–15 的留出符号，wide 对 narrow 的优势仍是 +0.25（9 正 5 负 2 平）；
  而带 seed 固定效应的 logistic 回归把臂间差全归到 no 题次数上（每 10 道 −2.4，z = −3.4；
  wide 臂自己的系数 −0.03）。

所以 E **分不开**"相等对的多样性"和"留出符号的 no 暴露"。两者指向同一个结构性问题：
在这个课程里，一个符号的相等对只有它自己（`same(a,a)`），所以训练里的"答 yes"永远可以
由"这一对是记住的"来解释，留出的相等对则由"这个符号只在 no 题里出现过"来解释。训练
数据本身不能区分"相同 → yes"和"这一对 → yes"。

读法：多样性把"相同"从 21% 推到 47%，但推不到可靠归纳，延长训练也不起作用。在这个
规模下，逐对记忆比关系归纳便宜。要让关系成为唯一的拟合，课程得让"答 yes"不再与符号身份
重合——例如让相等关系作用在可组合的对象上，使同一个符号既出现在 yes 题里也出现在 no
题里。这是下一轮的事。

### 14.8 结果 C2：置信门——分支有了空间，主读数没有过线

C2 没有新的训练。五个模型都在本实验的进程里从三份 portable 文件重新加载：8 个 seed 的
checkpoint 哈希与第三轮的记录一致，重新解码的回答与第三轮保存的逐题回答逐条相同。这
同时是对第三轮 40 个 checkpoint 的一次冷启复核。

8 个 seed 的 `combo`（四规则宏平均）正确率：

| 策略 | 正确率 |
|---|---:|
| 草稿（A 的 `none` 模型） | 0.8596 |
| 全部升级为表决（4 个 grown 模型取多数，平局保留草稿） | 0.8724 |
| 逐题取较好者（需要标签，仅作上界） | 0.8900 |

- **这个分支确实会改变回答**：草稿与表决在 3.95% 的题上不同，在 `low` 上是 11.0%。
  答错的草稿自预测误差更高，差 **+0.166**（8/8 seed，t = 6.93）。
- **可赚的空间**：上界 − 草稿平均 +0.030（sd 0.012，8/8 为正），但 seed 93（+0.016）和
  seed 98（+0.014）低于预声明的 `branch_room` 门槛 0.02。门槛 **6/8 通过**，所以按事先
  约定，主读数**不作正式判定**；下面是描述性读数。

门的得分（逐 seed 配对差，n = 8）：

| 对比 | 均值 | sd | t | 正 / 负 |
|---|---:|---:|---:|---|
| **主读数**：自预测误差真实门 − 随机门，25 / 50 / 75% 三种预算的平均 | +0.0056 | 0.009 | 1.73 | 7 / 1 |
| 25% 预算：自预测误差真实门 − 随机门 | +0.0118 | 0.015 | 2.22 | 5 / 3 |
| 25% 预算：首 token 熵真实门 − 随机门 | +0.0110 | 0.008 | 3.80 | 8 / 0 |
| 50% 预算：自预测误差 / 首 token 熵真实门 − 随机门 | +0.0038 / +0.0065 | 0.010 / 0.007 | 1.06 / 2.46 | 4/4，7/1 |
| 75% 预算：自预测误差 / 首 token 熵真实门 − 随机门 | +0.0012 / +0.0026 | 0.009 / 0.008 | 0.37 / 0.87 | 6/2，5/3 |

各策略的绝对正确率（8 seed 平均；随机门对两种读数分别做数量匹配，所以有两个值）：

| 升级比例 | 自预测误差真实门 | 首 token 熵真实门 | 随机门（自预测误差 / 熵） | 其中 `low`：自预测误差真实 / 随机 |
|---|---:|---:|---:|---:|
| 25% | 0.8771 | 0.8755 | 0.8653 / 0.8645 | 0.8958 / 0.8562 |
| 50% | 0.8714 | 0.8704 | 0.8675 / 0.8639 | 0.8937 / 0.8688 |
| 75% | 0.8721 | 0.8715 | 0.8710 / 0.8689 | 0.8958 / 0.8896 |
| 100%（全部升级） | 0.8724 | 0.8724 | — | 0.8958 |

- 主读数方向一致但不显著（t = 1.73；n = 8 时 5% 双侧临界值是 2.36）。
- 最低预算处的次读数：熵读数显著（t = 3.80，8/8）；自预测误差读数 t = 2.22，差一点。
  它是 6 个"预算 × 读数"格子里的一个，主读数又没有过线，所以只算**局部正向信号**，
  与 §10 的说法同级。
- **收益集中在 `low`。** 25% 预算下 `low` 的正确率：真实门 0.8958，随机门 0.8562
  （自预测误差）/ 0.8458（熵），差 +0.040（t = 1.96）/ +0.050（t = 4.40，7/0）。swap /
  rev 的草稿已接近 100%，表决把它们推到 1.000；`same` 上表决反而略差（草稿 0.612 →
  0.594；上界 0.641），两种门在这一规则上都没有收益。
- **信号确实接到了有用的地方。** 把 8 个 seed 的 2,752 道有规则的题合起来看，答错的草稿
  494 道里有 414 道（83.8%）落在自预测误差最高的 25% 里；表决修好 76 道、改错 27 道。
- 25% 预算的真实门与"全部升级"正确率相当（差 +0.005 / +0.003），升级的开销约是四分之一。
  门在这里的作用是**省开销**，不是提高上限。

读法：按 Eden 自己的判据（真实门必须赢过等开启率的随机门），这次分支有了空间，无标签
信号也接到了一条有用的分支上；但 8 个 seed 的主读数没有过线，另有 2 个 seed 的空间本身
低于门槛。结论是"有局部正向信号，尚不是稳健的通用优势"。

### 14.9 证据边界

- 任务与规模同 13.8：五条合成规则、10 万参数、单个课程族。D 的结论是关于"新符号的
  embedding 落在哪里"，不是关于自然语言里的新词；C2 的结论是关于这一种分支。
- **D 分不开"规则不外推"和"读不出离群符号"。** `swap` / `rev` 的答案里要输出新符号
  本身，读出经过 tied embedding，所以 random_norm 下的下降可能有一部分来自输出端的
  几何，而不是规则本身。两条旁证指向"两边都有"：`same` 的答案是 yes / no，不经过符号
  读出，它在 random_norm 下与见过的符号持平（−0.0005）；两个参数的 `swap` 也比三个
  参数的 `rev` 更耐得住离群。试过一个绕开读出的内部探针（答案位置的隐藏状态与各参数
  位置隐藏状态的余弦相似度），它在见过的符号上就验证不过（swap 0.76 / rev 0.65，而正式
  打分是 1.000；[probe_sides.py](<work/dev/probe_sides.py>)、
  [日志](<work/dev/probe_sides.log>)），所以没有采用。
- D 的读数是完整候选集内的强制选择（2 选 1、6 选 1），真实解码没有这个候选集；它衡量
  的是候选之间的 NLL 排序。span 向量不是训练符号，只是落在它们中间；"区域"是一个
  几何上的说法，没有测过它的形状和边界。插值表与"错误的样子"是事后探索。
- C2 的 `branch_room` 门槛在 2/8 个 seed 上没过，主读数按约定不作正式判定；最低预算处
  的次读数是 6 个"预算 × 读数"格子里的一个。表决的四个模型与草稿是同一初始模型、同一条
  batch 序列的近亲（生长在第 500 步才开始），错误相关，分歧只有 3.95%；一个真正不同的
  分支（重采样、弃答、另一个模型）可能有更大的空间，也可能更难被门识别。
- E 的 wide 臂一次改了三件事（不同相等对的个数、每对的重复次数、留出符号在训练 no 题里
  的出现次数），本轮分不开哪一件在起作用（14.7 的事后分析，两种方法给出的答案不一致）。
  1500 步的臂有 4 个 seed 没过 `train_same_fit`，涉及它们的对比只作描述。读数只有 8 个
  留出相等对，步长 0.125，seed 内的变化常常只是一两对的进出（例如 seed 113 的 narrow
  从 1500 步的 0.50 掉到 4500 步的 0.25）。

### 14.10 结论

| 实验 | 问题 | 结论 | 依据 |
|---|---|---|---|
| D | 学到的规则是否依赖训练符号 | **既不是逐符号，也不是符号无关**：规则在训练符号 embedding 张成的区域内插值，不外推 | span 下 swap 0.99 / rev 0.94；random_norm 下 0.65 / 0.37；事后插值逐点下降 |
| E | "相同"为什么学不成；多样性和步数 | **多样性有帮助，但没有学成**；步数没有可测的作用 | wide − narrow +0.26（t = 3.97，13 / 2 / 1）；wide / 4500 的 yes-recall 0.47，学会的 seed 5/16；预声明判据四条臂都是否 |
| C2 | 有空间的分支上，置信门是否有益 | **局部正向信号，主读数没有过线** | 主读数 +0.0056（t = 1.73）；25% 预算 +0.0118 / +0.0110（熵读数 8/8）；`branch_room` 6/8 |

对本轮三个问题的回答：

1. **规则是不是符号无关的？** 对落在训练区域里的符号是的，对任意新符号不是。模型把
   swap / rev 学成了 embedding 空间上的平滑函数：新符号只要落在训练符号中间就能用，
   落到区域外就失灵。Eden 式的"概念"在这里对应一片连续区域，而不是一个离散变量；一个
   随机初始化的新符号要被当作符号使用，它的 embedding 得先被训练进这个区域。
2. **"相同"为什么学不成？** 因为在这个课程里它不必被学成关系：模型记住的是"向量 v 与
   向量 v 相等"这个具体实例（改名成新 token 但保留原向量，训练对仍 100%、留出对仍 20%；
   换成区域中间的 span 向量，两者立刻拉平成同一个 56%），而不是关系本身。多样性能把
   yes-recall 从 21% 推到 47%，但 16 个 seed 里只有 5 个学会；延长训练不起作用。
3. **分支有了空间之后，置信门有益吗？** 有局部的正向信号：最低预算（25%）处真实门比
   随机门高 0.011（熵读数 8/8），收益集中在 `low`，答错的草稿有 84% 落在自预测误差最高的
   25% 里。但主读数（三种预算平均）不显著，另有 2 个 seed 的可赚空间低于门槛。

与第三轮合起来看：Eden 的三个机制在 10 万参数、五条规则的协议下都没有给出稳健的收益。
能复现的正向信号有两条——无标签的自预测误差能识别答错的草稿（C、C2），以及它接到一条
行为确实不同的分支上时在最低预算处的局部优势（C2）。按 13.9 的约定，这三个机制仍不接入
默认 trainer。

下一步若继续：(1) 把"相同"的正例与符号身份解开——让相等关系作用在可组合的对象上，使
同一个符号既出现在 yes 题也出现在 no 题里，再分开测多样性与暴露各自的贡献；(2) 测"绑定
成本"——一个随机初始化的新符号需要多少训练例，规则才对它生效；(3) 置信门换一条与草稿
错误不相关的分支（重采样或另一个模型），seed 数加到 16 以上再判主读数。

## 15. 处置与入库范围：无用机制静默、隔离与忽略规则

### 15.1 处置总表

三、四轮的结论合起来看：这批从 Eden 提取的机制在 10 万参数、五条合成规则的协议下**没有
一个拿到接入默认训练的证据**。处置原则是：**默认训练路径完全不含它们；实验脚本和测试
保留在仓库里供复核和审计，但只作为独立的研究基准运行；原始运行产物不进 Git**。

| 机制 | 实验结论 | 在默认训练里的状态 | 代码与产物的处置 |
|---|---|---|---|
| 误差优先重放（`ErrorReplayMemory`） | 均匀重放能保住 memory 内的内容；误差优先相对均匀重放无稳定增益（§6、§10、§11） | **未接入**：`trainer.py` 不导入，默认配置无开关，`ErrorReplayMemory` 不被 `adhara_core` 导出 | `adhara_core/replay.py` 保留为独立可选模块；其测试保留 |
| 惊奇锻造（SSE 选父 + 惊奇签名方向） | **无益**：surprise − random = −0.0008（t = −0.04），生长本身也无收益（§13.5） | **未接入**：只在 `scripts/bench_gwt_forge.py` 里 | 脚本与测试保留，标注为负结果基准；不加进默认生长规则 |
| 自上而下假设辅助损失 / 假设验证器 | **无益**：信息阶梯不爬升，候选集内验证 53.9% 对贪心 85.8%（§13.6） | **未接入**：只在 `scripts/bench_gwt_hypothesis.py` 里 | 脚本与测试保留，作为负结果基准 |
| 置信门升级深度 / 升级表决分支 | 深度升级**不可判**（无空间，§13.7）；表决分支**主读数没过线**、局部正向信号（§14.8） | **未接入**：只在 `scripts/bench_gwt_confidence_gate.py`、`scripts/bench_gwt_gate_panel.py` 里 | 脚本保留为研究基准；`branch_room` 与主读数的门槛规则原样保留，不改判据 |
| 符号改名 / 构造新 embedding 迁移 | **既非逐符号也非符号无关**：区域内插值、区域外失效（§14.6） | **未接入**（这是诊断手段，本身也不是训练机制） | `bench_gwt_symbol_transfer.py` 与 `gwt_round4_common.py` 保留，供后续"绑定成本"研究 |
| 相同关系的多样性 × 步数课程 | **有帮助但没学成**（yes-recall 0.21 → 0.47，远低于判据 0.8，§14.7） | **未接入**：默认课程不变 | `bench_gwt_identity.py` 保留，作为未解决的抽象问题的复现入口 |
| clean-birth gate 与全 SRG delta 遗传 | 学习门槛原则有用；全模型 delta 不是政策遗传（§12） | **未接入**默认训练（`train_adhara_em.py` 里的 `write_gate_threshold` 是原有的写入路由门，与此无关） | 保留在 `scripts/bench_gwt_inheritance_gate.py` 与既有审计/测试中 |

### 15.2 怎样"静默 / ignore"

1. **运行产物全部忽略。** `.gitignore` 原本就有 `work/`（第 33 行）。本轮所有的原始运行
   目录、checkpoint、合并汇总（`*_merged_20261226_summary.json`）、审计 JSON、开发探针与
   日志都在 `work/` 下，**一个都不进提交**。它们在本地保留，文档中的链接指向本地路径；
   克隆仓库的人在本地跑脚本即可重新生成同样结构的产物（seed 和协议都已写死在脚本里）。
   文档里引用本机外部路径的 Eden 参考链接（`gwt_inheritance_research/...`）属于研究背景，
   保持原样，不复制外部仓库文件进本仓库。
2. **默认训练代码零引用。** 核查过 `adhara_core/`、`adhara_em/`、`scripts/train_srg.py`、
   `scripts/train_adhara_em.py`：没有任何一处 import 本轮或第三轮的实验模块，也没有
   `ErrorReplayMemory`。所以训练时既不会执行这些机制，也不会多算任何开销——这是比
   "加一个默认 False 的 flag"更彻底的静默。
3. **不改正式运行的脚本内容，用测试守住边界。** 审计器会比对磁盘上脚本的哈希与运行
   `plan.json` 里记录的 manifest，所以正式跑过的脚本**一个字节都不改**（只在新脚本/文档
   里写说明）。为了防止以后有人误把负结果机制接进默认训练，新增隔离守护测试
   [tests/test_gwt_research_isolation.py](<tests/test_gwt_research_isolation.py>)：
   - 用 AST 检查 `adhara_core/`、`adhara_em/` 的所有模块以及两个训练入口脚本，禁止
     导入任何实验机制模块或 `ErrorReplayMemory`；
   - 禁止 `adhara_core/__init__.py` 导出 `replay`；
   - 检查 `SRGConfig` 不含任何本轮机制的开关字段；
   - 检查 `.gitignore` 继续忽略 `work/`，同时实验脚本文件仍在仓库里、可审计。
   一旦有人把这些机制接进默认 trainer，测试立即失败，必须先回到本文档改写结论。
4. **负结果的判据不事后放宽。** C2 的 `branch_room`（6/8）和 E 的 `train_same_fit`
   （中点 14/16）按预声明规则判为"门槛未全过、对应读数不作正式判定"；脚本里的判据和
   `symbol_abstract` / `identity_abstracted` 标志保持原样，不为了让结果"好看"而改阈值。

### 15.3 本次提交包含与不包含的内容

- **包含**（全部在 `gwt-branch` 分支，无 merge、无 push）：
  - `docs/gwt_reuse_research.md`：§13（第三轮 A/B/C 与 XPU 交叉核对、审计与边界）、§14
    （第四轮 D/E/C2、事后探针与已修正的归因）、本节（处置与隔离规则）。
  - 第三轮脚本：`gwt_abstract_common.py`、`bench_gwt_{forge,hypothesis,confidence_gate}.py`、
    `audit_gwt_abstract.py`（`bench_gwt_replay.py` 此前已在版本库中，未改动）。
  - 第四轮脚本：`gwt_round4_common.py`、`bench_gwt_{gate_panel,symbol_transfer,identity}.py`、
    `audit_gwt_round4.py`。
  - 测试：`test_gwt_abstract_common.py`、`test_gwt_transplant_benchmarks.py`、
    `test_gwt_round4.py`、`test_gwt_research_isolation.py`（隔离守护）。
  - `.gitignore`：只加注释说明 `work/` 为何继续忽略，忽略规则本身不变。

本次提交的完整回归：**332 passed、0 failed**（含 32 条隔离守护测试），1,236 秒。所有 13 个
正式运行目录（第三轮的 B / C / A / XPU 交叉核对与第四轮的 D / E / C2）的 `plan.json` 源码
清单哈希与提交时的文件逐一核对一致。
- **不包含**：`work/` 下的一切（原始运行、checkpoint、合并与审计 JSON、事后探针脚本与日志）、
  `adhara_core/` 与 `adhara_em/` 的改动（本轮零改动）、任何对默认 trainer 配置的改动。
