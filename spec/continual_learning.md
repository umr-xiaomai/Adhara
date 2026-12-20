# 从对话学习

## 私人实例

将公开模型保存在独立目录。先导出私人副本，再启动服务。没有 `soul.pt` 的新目录会初始化随机模型。

```bash
python -m scripts.export_model_release --soul-dir souls/base --out-dir souls/personal --personal
python -m neural.serve --soul-dir souls/personal --host 127.0.0.1 --port 8766 --device auto --online-update-every 4 --auto-sleep-every 64
```

| 参数 | 行为 |
| --- | --- |
| `--read-only` | 可生成回答，关闭教学、写入、睡眠、保存和结构修改。公开 Space 使用此模式。 |
| `--online-memory-steps` | 每次通过准入后对快权重执行的更新步数，服务命令行默认 3。 |
| `--online-update-every N` | 每 N 个获准写入的机主对话尝试一次受保护更新。设为正数后，明确教学、反馈也可立即触发。默认 0。 |
| `--online-experts-only` | 限制自动对话学习只更新微专家。手动睡眠使用请求中的 `train_experts_only`。 |
| `--auto-sleep-every N` | 机主定期睡眠，默认 64，设为 0 关闭定期触发。 |
| `--no-sleep-practice` | 关闭从待练习问题生成和筛选新练习。 |
| `--auto-save-every N` | 定期保存，默认 16。搬运模型前还应主动保存。 |

## 写入、反馈与纠错

1. `POST /api/chat` 默认只传 `text`。`recent_turns` 显式提供消息对，优先于 `use_history`。浏览器历史开关默认关闭。兼容客户端发送的完整多轮消息属于显式上下文。
2. 模型生成回答。准入检查决定能否更新快权重、记录本轮和授权后续反馈。`memorize=false` 仍允许读取当前快权重。测试从未写入的基线时请重新加载干净副本。
3. `POST /api/learning/teach` 使用 `question` 和 `answer`。`POST /api/feedback` 对 `turn_id` 传 `value=1` 或 `value=-1`，纠错另带 `corrected_target`。单独负反馈将未决问题留给教师。`POST /api/learning/prefer` 接收 `prompt`、`chosen`、`rejected`。
4. 显式教学在写入成功后登记修订摘要，清理同题旧训练目标。聊天不读取该摘要来回答问题。反馈条目与回放可能含原文，按私人训练数据处理。
5. `POST /api/learning/status` 查看待求证问题与最近一次睡眠结果。`/api/learning/lab/start`、`advance`、`cancel` 和 `/api/learning/next` 管理有预算的实验。验证通过的结果进入训练。已删除旧的答案查询、记忆编译和直接注入路径。

## 调整与回滚

一般对话的自监督练习使用机主输入。数学练习从受限整数表达式生成互斥的训练、验证和审计集合。开放文本练习按稳定摘要分组。未确认的模型回复不能作为正确标签参加睡眠训练。

机主明确纠错可触发微专家训练，并在允许时从最后两层选取一个前馈输出矩阵。候选更新需要改善新目标，且通过旧知识、累积漂移和适用的迁移检查。固定探针位于 `evaluation/sleep_probes.jsonl`，也可在模型目录提供专用 `sleep_probes.jsonl`。`sleep_anchors.jsonl` 仅由操作者另行提供，属于训练材料。固定探针用于验收，不作为回放训练样本。

候选失败时恢复该轮更新前的状态，已经获准的在线快权重写入可以保留。通过验收会保存模型。`accepted` 记录该轮检查结果，整题正确率和新题迁移率须独立测量。

## 运行边界和迁移

- 服务命令默认绑定回环地址。`default` 代表机主，用户 ID 仅负责选择快权重槽。不同用户共用慢参数。对外服务需要独立的访问控制，可写实例只允许受信任的客户端访问。
- 项目不再内置自然语言黑名单。部署方可将 `ADHARA_WRITE_POLICY` 指向 JSON 文件。可用字段为 `injection` 和 `unsafe`，值为非空字面片段组成的数组。检查使用 Unicode 规范化、忽略大小写和空白，不接受正则。它只能阻止写入。未配置时使用数值、重复度和信任度等检查，无法按具体语义拦截注入。
- `POST /api/save` 将当前机主权重写回存档。使用 `--personal` 导出三个模型文件。需要恢复完整训练进度时另行保护整个私有运行目录。删除快权重或回放不会抹掉已进入共享慢参数的知识。
- 升级旧实例时使用新目录，先备份原有训练数据。旧模板和证据账本无需迁移。先前学进参数的内容仍可能被模型生成。公开导出拒绝带有个人运行标记的目录，无法为来源不明的权重脱敏。

[回忆与迁移实测方法](memory_recall.md)
