# LongTutor 真实导师稿的句末选择

2026-12-16。固定 420 名训练学生与 140 名开发学生，基于既有联合 42 和联合 314 的 7B 回复。运行路径为 [本轮目录](../../../outputs/pa_opsd/tutor_handoff_20261216_r1)，标注在 [训练与开发核算](../../../data/pa_opsd/tutor_handoff_20261216)。[结论](../../../outputs/pa_opsd/tutor_handoff_20261216_r1/结果.md) · [审阅](../../../outputs/pa_opsd/tutor_handoff_20261216_r1/审阅.md) · [逐句对照](../../../outputs/pa_opsd/tutor_handoff_20261216_r1/view01/逐句对照.html)。

## 实现与输入

- `pack.py` 读 lesson_rank_20261216_r1/pack01 的公共消息和训练记录、grounded_opd_bupt_20261215_r1/uniform 的 rollouts 与 generate、grounded_replication_20261216_r1/joint314 的 generate。需要本地已归档的 Qwen tokenizer。按真实题号抽取 79 份无图训练稿，保留开发原文 280 份。P 是首个实质步骤，E 是首个错误，D 是首个直接答案。标签文件首行是输入哈希，行号从 0 起，三位 36 进制记录句段位置，1 起算，0 表示无。A 是仍能交给学生做的具体中间问题，另用十进制行号和句段号。没有同学作答过程的地方不能据此断定学生犯了什么错。
- `learn.py` 用 `model.py` 的成对逻辑损失学习停止位置，累计三轮，每轮每臂至多 12 份训练稿。词项、位置和后文只取自模型原稿。`evaluate.py` 用已保存的决定核算无图开发。训练题上选出的静态规则为满 110 字后的首个合法位置，长度用 Python 字符数，含标点及换行。图题全部保持原稿。
- `ask.py` 另学具体追问的停笔点，包括只用下一句是否出现算式的弱标签和显式 A 标签，每轮至多 8 份。`qaudit.py` 另报文中任一有效问题和最后一句有效问题。`verify.py` 独立枚举保留内容、核对全部计数和复跑文件，另查相似题与旧标签。`source.py` 核对适配器文件、实际输入 token、可见历史时间与显式引用题号。
- `accept.py` 在每一轮新训练题上用上一轮提案和全文的合格差做监督，累计拟合是否采用改稿。第一轮用固定 110 字规则。第三轮按预测正值采用当前提案。接受器只读候选和原稿。只有提案来自上一轮，选哪些题进训练仍依赖同一套已有标注。
- `prepare.py` 核对固定上游、旧分、参考和全文，按学生样本键与逐字文本去重，写明每组选择和缺项。`judge.py` 仅为用户已单独授权的本轮任务，绑定本轮清单哈希、180 个磁盘名额与北邮指定网关。此授权不得用于新一轮。离线复跑不要运行此入口。`content.py` 用已保存的裁判原文和原版解析重放请求，重算每组四维均分、缺分界和题簇配对区间。`ceiling.py` 计算接受器和五种候选的可达上界。`view.py` 只读本地文本生成 HTML。
- LongTutor 评测代码固定在 `ba40af3b9e976f5960c42a15a645c0e9c3a7d718`。仅复用 Content 单项，改稿是对既有正文的截取。模型推理入口没有增加特权信息，未执行新的 7B 更新，未改变诊断。整段先生成再选择，没有节省生成 token。
- `independent.py` 从原始回执重建主表，`whole.py` 复用旧联合 314 在同一开发集的已核验评分，追加完整稿选择对照。两份评分缺失保留上下界。

## CPU 与本地复核

在 D:/OPSD 的现有 Python 环境中使用 numpy、scipy、scikit-learn、tokenizers、openai。脚本依赖本地已固定的训练数据、预测和原评分包。用新输出目录，不能覆盖已存实验。下面的命令不访问裁判，不启动 GPU。

```powershell
$src = 'outputs/pa_opsd/tutor_handoff_20261216_r1'
$dest = 'outputs/pa_opsd/tutor_handoff_20261216_replay02'
$entry = 'scripts.experiments.tutor_handoff'
& ./scripts/experiments/tutor_handoff/rerun.ps1 -Directory $dest
python -X utf8 -m "$entry.verify" "$src/verify03" $dest
Copy-Item -LiteralPath "$src/选择性停笔约定.md" -Destination $dest
python -X utf8 -m "$entry.accept" "$dest/acceptshort01" short
python -X utf8 -m "$entry.accept" "$dest/accept01"
python -X utf8 -m "$entry.source" "$dest/sources01"
python -X utf8 -m "$entry.content" "$src/recount01"
python -X utf8 -m "$entry.ceiling" "$dest/upper01" "$src/recount01"
python -X utf8 -m "$entry.view" "$src/view02" "$src/recount01"
python -X utf8 -m "$entry.independent" "$src/independent02" "$src/recount01" "$dest/upper01"
python -X utf8 -m "$entry.whole" "$src/whole02" "$src/recount01" "$dest/upper01"
python -X utf8 -m unittest discover -s tests -p "test_tutor_handoff*.py" -v
```

`rerun.ps1` 只复跑到待评清单，另外的离线计分读取最初归档的回执。若目录已用，请为每一步另取新名。`verify.py` 的第一个参数放在原始运行下。真实运行的八个阶段见 [复跑记录](../../../outputs/pa_opsd/tutor_handoff_20261216_replay01/status.log)，其余见 [追加复跑](../../../outputs/pa_opsd/tutor_handoff_20261216_replay01/extra.log)。每个阶段输出权重或逐题决定、配置、评分或依赖哈希，真实请求以 content/slots 为准。
