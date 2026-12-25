# LongTutor 128 份示范和教师备课材料核验

本目录做训练前材料核验。无模型训练、Qwen 前向、开发集选稿、封存集访问或官方评分。结果在[本轮目录](../../../outputs/pa_opsd/reliable128_20261221_r1/)。样本编号为固定清单 fit 的 1 至 128，切勿按文件夹名或另一批实验的序号拼接。

## 输入和范围

- [固定名单](../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json)来自第一轮 420 人训练池。用 [M2u 实际训练包](../../../outputs/pa_opsd/main24_20261221_r1/equal_fit02/payload/fit.jsonl) 与历史的首版示范联合组对齐。这批示范 115 份来自 DeepSeek，13 份沿用专家稿。所有人均保留。开发集只用标识、当前题号和输入边界做隔离检查，未使用开发回复决定修改。纵向历史由项目归档的 sft_legacy 逐人取 199 条，只允许用严格早于当前且卡上可见的记录写教学材料。
- [预注册](../../../outputs/pa_opsd/reliable128_20261221_r1/预注册.md)、[题图补充](../../../outputs/pa_opsd/reliable128_20261221_r1/图题与复核补充.md)、[局部改稿](../../../outputs/pa_opsd/reliable128_20261221_r1/局部修订执行说明.md)、[卡外复查](../../../outputs/pa_opsd/reliable128_20261221_r1/卡外记录复查说明.md)分别记录什么时候增加了哪些检查。最后一项是补充分析。
- R0 是旧示范原文。R1 为上次整篇改写的实用稿。两者教师收到的增量均为 T0，含专家参考片段。R2 是固定历史开场加 DeepSeek 本次受约束正文，T2 是独立生成的备课。R3 是经逐条审阅、局部改正并恢复旧句的最终候选，T3 由事实和数学关系单独编写。补查稿在冻结对照后只做局部修改。具体改动和证据见两项补查说明。训练设计中教师不读 R3，学生不读 T3。未经证据核对的推测、答案库、模型判定和测试句不得写进拟用训练包。
- 运行环境与本仓库其他 128 人实验相同。Windows Python，按仓库既有 tokenizer、本地模型和数据路径运行。Chrome 与 Playwright 仅做离线 HTML 检查。

## 复核现有结果

从 D:/OPSD 运行以下本地命令，不发网络请求。不使用 Python 的 -O 优化开关。完整复算需要匿名终审结束且 final01 存在。

```powershell
python -X utf8 -m scripts.experiments.reliable128.ledger
python -X utf8 -m scripts.experiments.reliable128.expanded
python -X utf8 -m scripts.experiments.reliable128.checks
python -X utf8 -m scripts.experiments.reliable128.state_read verify
python -X utf8 -m scripts.experiments.reliable128.prior_topics verify
python -X utf8 -m scripts.experiments.reliable128.referents verify
python -X utf8 -m scripts.experiments.reliable128.clarify verify
python -X utf8 -m scripts.experiments.reliable128.updated verify
python -X utf8 -m scripts.experiments.reliable128.sources verify
python -X utf8 -m scripts.experiments.reliable128.materials verify
python -X utf8 -m scripts.experiments.reliable128.overlap verify
python -X utf8 -m scripts.experiments.reliable128.lineage verify
python -X utf8 -m scripts.experiments.reliable128.finalize verify
python -X utf8 -m scripts.experiments.reliable128.report verify
python -X utf8 -m scripts.experiments.reliable128.admission
python -X utf8 -m pytest -q tests/test_reliable128.py
```

## 实际执行顺序

以下是生成时所用模块。带 start 的命令会向北邮发真实请求，已经完成的结果应直接核验。各轮重试保留原任务、温度和映射，仅重发没有可用结果的编号，绝不根据判定内容重抽。每一次新的整体实验要使用新目录，并重新核对相应的样本、题面、专家参考段、逐题登记与审阅。逐人登记只适用于本轮冻结文本，不能当成泛化分类器。

```powershell
python -X utf8 -m scripts.experiments.reliable128.prepare
python -X utf8 -m scripts.experiments.reliable128.requests start author
python -X utf8 -m scripts.experiments.reliable128.figures
python -X utf8 -m scripts.experiments.reliable128.math_check math01
python -X utf8 -m scripts.experiments.reliable128.replay
python -X utf8 -m scripts.experiments.reliable128.judge make blind1
python -X utf8 -m scripts.experiments.reliable128.requests start blind1
python -X utf8 -m scripts.experiments.reliable128.local
python -X utf8 -m scripts.experiments.reliable128.arbiter pending 1
python -X utf8 -m scripts.experiments.reliable128.arbiter freeze
python -X utf8 -m scripts.experiments.reliable128.judge make blind2
python -X utf8 -m scripts.experiments.reliable128.requests start blind2
python -X utf8 -m scripts.experiments.reliable128.arbiter pending 2
python -X utf8 -m scripts.experiments.reliable128.state_read write
python -X utf8 -m scripts.experiments.reliable128.prior_topics write
python -X utf8 -m scripts.experiments.reliable128.release freeze
python -X utf8 -m scripts.experiments.reliable128.referents freeze
python -X utf8 -m scripts.experiments.reliable128.sources freeze
python -X utf8 -m scripts.experiments.reliable128.materials freeze
python -X utf8 -m scripts.experiments.reliable128.overlap freeze
python -X utf8 -m scripts.experiments.reliable128.lineage freeze
python -X utf8 -m scripts.experiments.reliable128.clarify freeze
python -X utf8 -m scripts.experiments.reliable128.updated freeze
python -X utf8 -m scripts.experiments.reliable128.requests start blind5
python -X utf8 -m scripts.experiments.reliable128.clarify pending
python -X utf8 -m scripts.experiments.reliable128.requests start blind3
python -X utf8 -m scripts.experiments.reliable128.release pending
python -X utf8 -m scripts.experiments.reliable128.finalize publish
python -X utf8 -m scripts.experiments.reliable128.report publish
```

- `prepare.py` 检查输入和题目时间，`cards.py` 给已有数学联系补充限定、可引用题意和历史正误。作者使用有约束的独立会话，收到待改稿，未收到标准答案。题库及原图在数学验算与复核中使用，图像未进入教学提示。选择题要核对计算结果、选项文本和题库标签三者，不能仅看标签一致。
- `local.py` 写出初读。初读清单按当时已有源文件校验，不用后来新增的登记重写旧快照。Codex 审阅了原文、题卡、原图和算式。两轮模型匿名判读都按人重排，单次请求包含同一人的多稿，无法保证各稿判断独立。标记只用于核查，非人工金标。第一轮检查旧稿及受约束稿，第二轮复读旧稿和冻结候选并核查构造句。具体差异逐人留在 resolve 表。
- `preserve.py` 读取逐条修改说明。$ 表示原文，@ 取当前已核实的开场，% 取核改后的受约束稿，~ 取原文范围，! 添加文字，= 做指定替换。`guard.py` 检查证据、时间、正误与若干易错条件。`checks.py` 检查真实语句变异与四类对照句。规则见过历史坏句，须单报已知 17 例与未参与补改的题。构造题按当前题散列分组，句型来自同一程序，不是独立自然错误集。
- `arbiter.py` 禁止有未审争议时进入下一阶段。标签 H 为卡内无依据或冲突的旧经历，P 为无证据的解法、速度或错因，S 为能力或状态推断，M 为明确数学错误，V 为未核实推测或不清楚的前提，I 为原图单独支持的细节，A 为代答任意小问，L 为有据且可用的联系，N 为至少一步正确且可操作。按每人每版本是否出现计数，类间可重叠。“有步骤且没代答”允许别处仍有错误。每个有风险类别由 `anchors.py` 至少定位一处原句。卡外 H 另由 `expanded.py` 区分完整历史支持、同刻、指代不清及矛盾。
- `count.py` 固定 128 人各版本一一配对，以当前题号为簇重抽 20,000 次，种子 42。开发集上的首答提升不在此统计范围内。`replay.py` 只核查历史 M2u 训练轨迹。`edition.py` 按真实接口验证新稿的输入 token、标签、偏移、长度及重建轨迹。只测历史权重的直接监督，新稿尚无梯度和更新。
- `requests.py` 使用项目已有北邮客户端、Windows 加密凭据和静默进程。每次先记占用再发，SDK 不重试。原始 384 个任务及故障重试按 440 次控制。另有 2 人的选项和 16 人的指代补查，全任务上限 472 次，使用同一账本，低于用户规定的单任务 1,000 次。非流式默认每个任务至多 3 次，流式至多 5 次，跨批次累计。`$env:RELIABLE_STREAM='1'` 仅切换北邮判读传输方式，消息和判定条件不变。长输出、传输故障、无效 JSON、没有完整结束标记的流式返回都保留。`ledger.py` 按占用、请求散列、有效性、用量和预算复核，已收到有效判定的稿件不得再发。
- `finalize.py` 按冻结输入重建，核对两路合格及所有失败记录后才在独立目录生成拟用包。输出中的 `fit.jsonl` 只允许与旧包不同的两个字段为 content 和 teacher，前者只作 CE，后者只在训练时给冻结教师。该文件没有注册到训练队列。逐人网页不含账号，原始训练包与复核输出仍属本地研究数据，不要向外分发。
## 补查和交付

- 两次匿名对照固定不动。另查 [旧题选项](../../../outputs/pa_opsd/reliable128_20261221_r1/旧题选项补查说明.md)与[旧题指代](../../../outputs/pa_opsd/reliable128_20261221_r1/旧题指代补查说明.md)，另外[明确新题和旧题的区别](../../../outputs/pa_opsd/reliable128_20261221_r1/新旧题区分补查说明.md)。blind4 在发送前由 blind5 替代，原表保留，发出请求数为 0。选择题与指代两项共 18 人追加检查。这 18 人各自有一份新示范和一份配对备课，其中 10 份备课有文字变化。其他 110 人按字节相同复用第二次判读。两次效果比较仍以全体 128 人为分母。每一份补查材料都须有复查理由，操作以各批完成、争议逐项登记为界，不可把上面整段命令直接粘贴并发。部分本地核验与匿名判读并行。
- `state_read.py` 复查原始学情，`sources.py` 复查旧示范请求，`materials.py` 核对前次快照，`updated.py` 核对交付文字、长度与末问，`overlap.py` 只以题号和样本标识查历史交集。`lineage.py` 根据已冻结的 128 人问题片段追溯两次 420 人原始训练的监督位置。首轮梯度日志只覆盖各批第一人，第二轮检查真实 CE 分支以及记录中的直接梯度，不能按未生效的 keep 字段判断。该补查不扩大本轮核验人数，也不回写旧训练。
- `natural.py` 只检查两轮模型报警与首轮证据记录的分歧。原文、模型意见、证据复核、最终交付分开保存。同型号模型的两票不能视为独立专家评定。`admission.py` 对已核对包做完整性检查，不能用来判定未知新句是否正确。任何训练前仍需在实际入口检查前缀、损失、梯度、权重和无特权首答。
- 结果按 [总表](../../../outputs/pa_opsd/reliable128_20261221_r1/结果.md)、[逐人对照](../../../outputs/pa_opsd/reliable128_20261221_r1/逐人对照.html)、[实际交付](../../../outputs/pa_opsd/reliable128_20261221_r1/交付材料.md)、[技术审阅](../../../outputs/pa_opsd/reliable128_20261221_r1/审阅.md)阅读。实际交付以 `final01/fit.jsonl` 和 `final01/manifest.json` 成对使用，旧稿与所有对照材料仅作核对，不可混入。
