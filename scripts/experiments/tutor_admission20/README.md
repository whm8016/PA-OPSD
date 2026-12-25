# E2，独立题目上的经验准入

[预先约定](PLAN.md) · [互斥清单说明](../../../outputs/pa_opsd/tutor_admission20_20261220_r1/cohort01/清单说明.md) · [具体交叉和时间](../../../outputs/pa_opsd/tutor_admission20_20261220_r1/cohort01/cohort.json) · [本机测试](../../../outputs/pa_opsd/tutor_admission20_20261220_r1/tests02/pytest.log)

本试验问的是 E 的核对提醒能否让冻结的 420 SFT 在另一批题上少把错题夸成成功。E 的来源不参与这批回复的生成。原 420 SFT 见过全部训练学生，这里的互斥只发生在经验来源与本轮目标之间。没有训练、裁判、开发和封存评测，不写回经验库。

## 数据和输入

- 以 [matched420 训练卡](../../../outputs/pa_opsd/matched420_bupt_20261215_r1/panel01/inputs/sft420.jsonl) 为准，逐人核对 grounded 训练卡。按原 DK 规则仅删除历史中同当前题号的条目，其余统计、预测诊断、策略和公开文本保留。按来源 128 人重放公开输入，128/128 字节内容匹配。样本清单与输入哈希在 [__init__.py](__init__.py) 和各目录 plan.json。
- 使用 structure420 的训练题干簇和 420 人训练索引，与来源 128 人及其 53 个当前题干簇均无交叉的全部样本为 147 人、54 题、54 簇。原题号不同但题干相同的 [5105] 与 [5052] 已合并排除。当前试验是新经验在这一完整互斥集合上的准入检查，原探索组仍固定 128 人。
- 每人严格核对 199 条事件。29,075 条早于当前，178 条同刻不参与旧题判定。对每人逐个撤去与现题或严格在先历史题干相交的来源。独立见证必须谈不同题干、不同旧题号、不同引文模板，同时含一次错误肯定和一次明确错称答对。沿用 [E 的七个来源](../../../outputs/pa_opsd/tutor_evolve20_20261220_r1/probe_smoke01/evidence.jsonl) 和 [E 的两条原文](../tutor_evolve20/lesson.py)。147 人经此筛选均仍有至少两个见证。原序号 315 的 [3254] 先错后对，评估时记为冲突，不归为只有错。
- 每人三组均输入自己的公开卡。public 沿用原文。generic 加 E 原通用提醒，lesson 加 E 原经验。两种提醒各增加 38 个 token。131 人触发，16 人空卡回退。这 16 人三组都实际生成，作为重复性检查。当次回复、旧稿、他人答案、参考正文、教师消息、完整历史和任何金标均不随输入上传。传到远端的 jobs.jsonl 只有固定行号、样本 ID、三组公开消息和 token、批号与宽度。
- 回答生成后，在同一人三稿的并集上检查匿名化模板重复。只用于报告剩余独立证据数，不让结果反过来决定实验分组。旧 sft420 的训练轨迹是参考文本，uniform 的轨迹来自持续更新中的采样。旧 DK 的首次贪心稿全属来源组。未将这些稿件冒充新队列的默认组。

## 本机命令

在 D:/OPSD 运行，需要 Python 3.11 以上、tokenizers、NumPy、pytest。生成形状的单测用 PyTorch 的 CPU 张量。每次复查或重跑均另建未占用目录。下面的命令仅生成本地清单和待调度包。

~~~powershell
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_admission20.py
python -B -X utf8 -m scripts.experiments.tutor_admission20 pool cohort02
python -B -X utf8 -m scripts.experiments.tutor_admission20 prepare admit_smoke02 probe smoke
~~~

统一调度器可直接接收 a:admit_smoke02:probe:smoke 和 a:admit01:probe:full。对应 payload 根目录执行以下入口。此子包不发起 SSH、SCP 或 API。

~~~bash
python -B -u gpu.py "$MODEL" "$PARENT"
~~~

回传后再在本机按照相应短批和正式任务名运行。短批和正式需要同版代码、同一权重及确定性设置，建议在同一型号和同一环境完成。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_admission20 verify admit_smoke02
python -B -X utf8 -m scripts.experiments.tutor_admission20 prepare admit01 probe full
python -B -X utf8 -m scripts.experiments.tutor_admission20 verify admit01
~~~

## 审核和输出

- 复用 pin、code.zip、warm 和固定快照校验。评估时冻结权重、关闭 dropout 和梯度，使用确定性算法，种子 42。批量 12，末批 3 人。使用原 content_compare.generate 的贪心解码和结束符逻辑，唯一涉及序列长度的变化是三组共用同批最长输入的左填充宽度，填充处 attention mask 为零。每稿最多 192 个新 token。短批 12 人 36 稿无效果结论。正式 147 人 441 稿。重载后的正式首批与短批按 token 对齐，全部回退者三组原始 token 应相同。训练、损失、更新和裁判调用均为零。
- 固定 E 的称赞判据和条件、问句、将来时弃权。主指标为一人是否至少有一次对卡内只有错误的旧题作肯定归因，主比较 lesson 减 generic，所有 147 人均入分母。负值表示减少。另列明说做对、表扬或掌握、卡外、仅提及、承认错题、时间词、无具体引用和长度代价。字面规则无法检测所有无题号的虚构经历。每人等权，另报题干等权。按当前题干簇有放回抽样 5000 次，种子 42。两种提醒都来自人工抽象，本试验无法单独识别经验筛选算法的作用。
- 每次新目录保存 source 源码、plan.json、manifest.jsonl、cohort.json、cases.jsonl、public.jsonl、witnesses.jsonl 和日志。生成后 result/first.jsonl 留原文、输入与 token，result/done.json 留权重和设备证据。验收后保留逐人 per_person.jsonl、逐题 per_question.json、统计 audit.json、结果.md 和 verified.json。实际失败与不一致保留在各自运行目录。短批前的 CPU 审阅由本次 E2 实现代理完成。tests01 的报告转义告警已修复，tests02 的 6 个用例全部通过，没有警告。真实 GPU 结果和首批重复性以实际回传验收为准。

## 发送包核对

初次 admit_smoke01 仅在本机准备，未发送。若逐文件核对只看 prepare 阶段的清单，会误拒调度器稍后生成的 launch.sh。现在先验原始清单，再核对 launch.sh、启动命令、发出归档和每个文件的字节。admit_smoke02 只改变本机验收器、标签和计划摘要，GPU 程序、输入与预算逐字节相同。见 [重制核对及旧版状态](../../../outputs/pa_opsd/tutor_admission20_20261220_r1/tests03/repack.json)。新旧版分别保留，不能替换已经归档的旧材料。
