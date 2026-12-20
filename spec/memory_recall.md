# 回忆训练和独立评测

## 一对相反事实

每组练习使用同一个问题和两个候选答案。两个分支的写入内容分别支持不同答案。每个分支读取自己的临时状态，回答时不携带历史。训练端使用随机生成的符号绑定、干扰与覆盖任务，也可以用 `ADHARA_RECALL_DATA` 指向外部 JSONL。每行提供两条相反的历史，格式如下。

```json
{"question":"K?","answers":["7","9"],"histories":[[["K=7",""]],[["K=9",""]]]}
```

`histories` 中每个分支是一串用户与回复二元组。正反分支对同一个提示交换正确答案与干扰答案。训练语料由操作者负责划分，保持与 `evaluation/` 分开。默认训练无需读取任何评测样本。`--transfer-every` 另行训练示范、纠正、迁移到新输入的能力。

模型按答案和结束符的平均对数概率评分。设正确候选分数为 `s`，错误候选为 `f`，写入前的分差为 `m0`，写入后的分差为 `m = s - f`。训练使用以下目标，两条分支各占一半。

```text
loss = -s + softplus(-m) + softplus(0.5 - (m - stop_gradient(m0)))
```

该损失引导模型提高正确答案的概率、扩大正确与错误候选的分差，并让写入带来额外增益。写入前对照不计算梯度。普通语言模型训练继续使用文档隔离与因果掩码。

## 复现实验

从原始公开模型目录 `souls/base` 出发。以下命令中 `cuda:0` 可改成 `cpu`。各实验都使用副本或临时状态。投影续训要求另一个空目录。

```bash
python -m neural.eval_recall --soul-dir souls/base --pairs 36 --seed 42 --device cuda:0 --no-generation
python -m neural.train_memory --source souls/base --output souls/tune --steps 64 --seed 42 --lr 0.0001 --transfer-every 8 --device cuda:0
python -m neural.eval_recall --soul-dir souls/tune --pairs 36 --seed 42 --device cuda:0 --no-generation
```

- `baseline`、`history_only`、`memory_only`、`both` 分开控制写入与历史。
- `ranking_accuracy` 在 72 个分支上统计正确候选得分更高的比例。`paired_flip_count` 要求同一问题的两个相反分支都答对。模型始终偏向同一答案时，二选一可得一半，但成对正确为零。
- `--no-generation` 只评候选排序。去掉该参数才能同时测生成。模型自行生成答案时不提供候选。

## 只带模型重启

```bash
for seed in 42 137 2026; do
  python -m scripts.eval_portable --soul-dir souls/base --pairs 6 --device cuda:0 --seed "$seed" --max-new-tokens 16
  python -m scripts.eval_portable --soul-dir souls/base --pairs 6 --device cuda:0 --seed "$seed" --max-new-tokens 16 --adapt
done
```

每次从公开原始权重开始，挑选 12 个不同主题，明确教入问题和答案。另取 12 个同主题改写，只用于评测。`--adapt` 对每条教学尝试一次受保护更新。无该开关时只写快权重。统一使用 FP32 模型、贪心生成和当前问题，去除答案首尾空白后做精确比较。

测试顺序依次为教学前、教学后、个人导出后的独立进程、重置快权重后。子进程仅收到问题和导出的三个文件。记录首个生成位置的全词表分数指纹与答案，分别检查重载一致性和学习效果。原问题在教学时出现过，能答对原题只证明对该测试有用。同一事实的改写和独立任务需要另报。三次抽样可能重复主题，不将它们当成 36 个独立知识领域。

## 其他诊断

```bash
python -m neural.eval_continual --soul-dir souls/base --device cuda --chat-sleep --seeds 52 53 54
python -m neural.eval_continual --soul-dir souls/base --device cuda --seeds 52 53 54
python -m neural.eval_lifetime --soul-dir souls/base --device cuda --pairs 3 --seed 42
```

第一条只给出算式，记录是否写入、保护性睡眠、参数变化和重载。冷测关闭实时记忆，按整段答案和结束符全部命中计分，损失只覆盖正文。第二条用两条不同规则检查示范后能否处理新组合。第三条是独立的原始睡眠实验，含保留、干扰、纠正和未写入对照。其更新不经过服务的保护环节。

[原始数据汇总](../evaluation/weight_only_audit.json) · [在线学习接口](continual_learning.md)
