# LongTutor 首次教学回答的监督对照

从 D:/OPSD 执行。入口为 `python -B -X utf8 -m scripts.experiments.tutor_loss20`。每条命令只启动一名隐藏的本地协调进程，状态、标准错误、进程号和参数写到[本轮根目录](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/)。已经存在的运行目录只用于原地恢复已启动任务的回传和核验，新运行用新标签。不要同时运行两条占用同一张卡的命令。

## 哪一项变了

[固定样本与参数](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/plan.json) · [最初设计](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/预案.md) · [补充损失设计](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/补充预案.md) · [历史复核补充](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/历史复核补充.md)

|目录|方法|直接对照|
|---|---|---|
|b0|正向 KL，前 8 个学生生成位置三倍，按权重和归一|同卡确定性复跑|
|b1|正向 KL，每个位置等权|b0，唯一主比较|
|b2|反向 KL，每个位置等权|b1|
|b3|对称 JS 散度，每个位置等权|b1|
|b4|对称 JS 散度整体乘四|b3，复核梯度幅度|
|b5|正向 KL，异题编号内数字三倍|b1 与 b0|
|b8|b5 标记在同一稿内循环平移半篇，数量相同|b5，检验位置|
|b6|正向 KL，显式运算标记三倍|b1|
|b7|反向 KL，教师熵高于 0.8 nat 时额外加一项前 16 个教师词重归一的正向 KL|b2|
|r0 和 r1|学生采样起始种子 314，分别保留前八位三倍与取消加权|只复核主比较的本地行为，方案见[第二种子核对](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/第二种子核对.md)|

所有完整组用 Qwen2.5-7B-Instruct a09a354，NF4、BF16，从第一次 420 SFT 的 8dee48a3 开始。原始归档 [joint01/payload](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/joint01/payload/) 固定 128 人 57 道当前题、开发 140 人 92 道题。训练人属于 420 人池，当前题号和学生均与开发不重合。可引用记录严格早于当前题并排除当前题号，原聚合与预测不重算。学生看原公开学情卡、已预测诊断和教学策略。教师看同题附加备课，固定 SFT 适配器。封存集不用。

每人先用公开前文和参考正文做含 EOS 的 0.5 CE。另一半沿本步学生采样的实际前文，冻结教师在该前文给出全词表分布。正向 KL 用教师对学生，反向 KL 用学生对教师。均按人先平均，再平均四人，直接梯度在第一个回答词由提示最后一位给出。训练没有另设诊断、策略或证据标签。每四人一步，32 步，AdamW 5e-5，无权重衰减，梯度裁剪 1，种子 42 加批次首行下标。各次从同一初始权重起跑。额外组复用同一个在线训练循环。标记基于实际生成的 token，不能预知尚未写出的内容是否正确。B7 借鉴 [Jin 等的熵条件](https://proceedings.mlr.press/v306/jin26e.html)，保留项目全词表反向 KL，区别见补充设计。

## 调度和回传

命令展示本轮所用标签，重跑须使用新目录。接入按[北邮指南](../../../docs/北邮普惠算力平台接入指南.md)。端口需对应在用实例并再次核对 GPU UUID 和 SSH 主机指纹。环境变化先更新本地接入清单，不沿用历史交接信号。主进程、SSH 与 SCP 均为 CREATE_NO_WINDOW，不更改平台或关机。

```powershell
$m='scripts.experiments.tutor_loss20'
$env:TUTOR20_PORT='21647'
python -B -X utf8 -m scripts.experiments.tutor_loss20.panel
python -B -X utf8 -m $m remote check access01
python -B -X utf8 -m $m batch b0_smoke02 b0_smoke03 b1_smoke02 b2_smoke01 b3_smoke01 b4_smoke01
python -B -X utf8 -m $m batch wait=d:probe01 b0_fit01 b1_fit01 b2_fit01 b3_fit01
python -B -X utf8 -m $m batch wait=b0_fit01,b1_fit01,b2_fit01,b3_fit01 b5_smoke01 b5_fit01 b4_fit01 b8_smoke01 b8_fit01 b7_smoke01 b7_fit01 b6_smoke01 b6_fit01
python -B -X utf8 -m $m batch r0_smoke01 r1_smoke01 repeat_pair r0_fit01 r1_fit01
```

固定教师筛选与错误反馈先在 21647 上做零更新训练池前向。21592 原由独立的 DK 会话使用。协调器收到归档、核验与空闲交接后，再检查两组回传散列、当前设备、进程、队列、基座九文件和适配器，回环传输通过后才启动下一阶段。下列两条分别是前向和带依赖的训练。前向中 b0_smoke04 另做一次真实更新复查。等待标签时仅轮询本地验收文件。

```powershell
$env:TUTOR20_PORT='21647'
python -B -X utf8 -m $m batch c:probe_smoke01:probe:smoke c:probe01:probe:full d:probe_smoke01:probe:smoke d:probe01:probe:full
$env:TUTOR20_PORT='21592'
python -B -X utf8 -m $m batch handoff=access02 c:matched_smoke01:matched:smoke c:matched01:matched:full b0_smoke04 t:initial_smoke02:probe:smoke:initial t:initial01:probe:full:initial e:probe_smoke01:probe:smoke e:probe01:probe:full p:probe_smoke01:probe:smoke p:probe01:probe:full
python -B -X utf8 -m $m batch wait=c:matched01,p:probe01 o:probe_smoke01:probe:smoke o:probe01:probe:full c:live_smoke01:fit:smoke:live c:live01:fit:full:live c:always_smoke01:fit:smoke:always c:always01:fit:full:always m:mask_smoke01:fit:smoke:mask m:mask_fit01:fit:full:mask m:placebo_smoke01:fit:smoke:placebo m:placebo_fit01:fit:full:placebo d:select_smoke01:fit:smoke:select d:select_fit01:fit:full:select d:brief_smoke01:fit:smoke:brief d:brief_fit01:fit:full:brief
```

外部分支在各自的 tutor_feedback20、tutor_harness20、tutor_cemask20、tutor_prune20、tutor_order20、tutor_evolve20、tutor_transfer20 目录提供 prepare 与 verify。由 batch 在上传前复核哈希与阶段，按 GPU UUID 加独占锁。远端每次由 gpu.py 启动，发包清单、回传归档、日志、逐题结果与权重各有凭据。短批按前 4 人 1 次更新，开发前 4 人只作技术检验。两次独立确定性基线短批的 392 个可训练张量与重载输出相同，才允许完整训练。最早未锁定算法的技术批不进入效果表。

## 评测边界

部署每批 12 人贪心生成，最多 192 词元。教师材料、审稿反馈、训练参考正文均不进入部署提示。诊断单项离线复核在 audit.json，保留空稿、各类人数、召回和混淆矩阵。使用固定预测，不能据此宣称分类改善。

```powershell
python -B -X utf8 -m $m grade validate replay01
python -B -X utf8 -m $m grade offline schedule01 b0 b1 b2 b3 b5
python -B -X utf8 -m $m grade score grades01 b0 b1 b2 b3 b5
python -B -X utf8 -m $m report comparison01 grades01
python -B -X utf8 -m $m history_review audit clock_check01 history
python -B -X utf8 -m $m reference audit reference01
python -B -X utf8 -m $m placement position_check01 b0
```

仅 score 会请求北邮 deepseek-v4-flash，温度 0，最多 2500 个完成词元。包含重试的本路上限 700，另一会话预留 300。原始 LongTutor 提交 ba40af3b9e976f5960c42a15a645c0e9c3a7d718，按同 ID、同官方消息及同版模型复用并重放原始解析，审阅所有原始回执、重试和缺失。四维均分与独立 overall 分列，按人配对、按题号整簇重抽 20,000 次，种子 42。缺值保留分母并给出 1 到 5 分的最坏与最好界限。这个分项不等于整套官方 JSON 协议。离线数学与历史判读在独立目录，不能代替教学正文评分。

模型任务只在完成并核验后才有 verified.json。技术状态、未完成和失败尝试见[实验留痕](../../../docs/实验留痕.md)与原始日志。所有回传确认完成后，用 idle check 做只读的显卡与队列复查，idle remind 仅在用户需要手动停止与释放时提醒，不操作平台。

## 自蒸馏、反馈和自进化的检查顺序

|问题|何时出现特权|口径与复跑|
|---|---|---|
|原卡是否提供可用旧题|离线只看本人的既往数据|[状态回放](../tutor_state20/)和[补查两题](../tutor_retrieval20/)|
|教师的历史栏如何取舍|只改变冻结教师看到的旧题，学生原卡不动|[筛题](../tutor_harness20/)、[等量删除](../tutor_prune20/)与[反序](../tutor_order20/)|
|审稿意见能否定位真实错误|看过整份稿后，重新计算同一处预测|[同稿审阅](../tutor_feedback20/)、[数学错词](../tutor_critic20/)、[给定切点的续写](../tutor_rewrite20/)|
|参考正文教了哪些学生看不见的数字|只在训练时改变参考交叉熵的监督位置|[删除和安慰剂对照](../tutor_cemask20/)|
|经验能否在新题上用|从训练池旧稿抽出经验，在另一些训练题试用|[给定题号的对错核对](../tutor_evolve20/)与[147 人独立题干上的经验准入](../tutor_admission20/)|
|学生是否利用正误、顺序和措辞|只用公开卡，交换相同旧题的结果标记|[首答及单词元](../tutor_transfer20/)、[换标相对排序](../../../outputs/pa_opsd/tutor_transfer20_20261220_r1/换标后相对排序.md)、[完整正误短句](../tutor_word20/)|

以下均为诊断用的零更新任务。短批验收后才运行相同输入与脚本的完整任务。依赖的所有学生权重必须已在北邮共享目录且散列通过。不要在同一台机器并发使用这些命令，发包前要先核验在用端口。若需多条串联，给同一条 batch 追加参数。V 与 W 不相互传递答案。

```powershell
$m='scripts.experiments.tutor_loss20'
python -B -X utf8 -m $m batch t:core_smoke01:probe:smoke:core t:core01:probe:full:core t:target_smoke01:probe:smoke:target t:target01:probe:full:target
python -B -X utf8 -m $m batch t:classroom_smoke01:probe:smoke:classroom t:classroom01:probe:full:classroom
python -B -X utf8 -m $m batch v:pressure_smoke01:probe:smoke v:pressure01:probe:full
python -B -X utf8 -m $m batch w:rewrite_smoke02:probe:smoke w:rewrite01:probe:full
python -B -X utf8 -m $m batch a:admit_smoke02:probe:smoke a:admit01:probe:full
python -B -X utf8 -m $m batch z:word_smoke01:probe:smoke z:word01:probe:full
```

## 离线复核

同一题号、稿件和引文在多次运行中仍须逐人对齐。独立审阅存放于 [tutor_readout20](../tutor_readout20/) 和 [tutor_agree20](../tutor_agree20/)。固定四类错误证据，第二次匿名复核不能覆盖原判。原始题、承载证据的句子、理由和逐人配对都保留。以下命令不调用模型。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_loss20.opinion stage opiniondeck01
python -B -X utf8 -m scripts.experiments.tutor_loss20.opinion lock opinionlock01 opiniondeck01 opinionsecond01.tsv
python -B -X utf8 -m scripts.experiments.tutor_loss20.opinion compare opinionpaired01 opinionlock01
python -B -X utf8 -m $m first_step firststep03 b0 b1 b2 b3 b5
python -B -X utf8 -m $m history_review audit front01 sft b0 b1 b2 b3 b5
python -B -X utf8 -m $m carry stage frontnew01 front01 clock_labels01 corelabels01
python -B -X utf8 -m $m carry rate frontlabels01 frontnew01 起点与题号新句.tsv
python -B -X utf8 -m $m relevance relationfront01 frontlabels01
python -B -X utf8 -m $m reference compare visibility01 reference01 comparison01 frontlabels01
python -B -X utf8 -m $m cross_read consistency01 comparison01 labels_cal01 detlabels01 b1labels01 b2labels01 b3labels01 sftlabels01 b5labels01
python -B -X utf8 -m $m excerpts phrases01 frontlocal01
```

- opinion 使用训练池 63 对有可核引文的意见。随机交换左右后，复核者按[修改意见双审](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/修改意见双审.md)约定给两条独立判断和理由。锁定文件按顺序每行填写五个制表符分隔字段，分别是序号、两个代码、两段理由，无表头。
- history_review 与 carry 使用[旧错题引用规则](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/错题引用判读.md)。新句判读首行是 # 加空格和 review.jsonl 的 SHA256，后续三列是序号、代码和原句片段，以制表符分隔。carry 只沿用完全相同的记录。relevance 再核对引用是否共享知识点路径。excerpts 只定位第一位审阅者先前摘出的错误证据，不能认定为首个犯错词。
- placement 重算训练 128 人的逐位梯度长度、控制量、裁剪和更新。first_step 只比较相同的前四份首批轨迹。reference 与 cross_read 读取已验收的 Content 回执，分别检查参考可见性、同一学生数学反例与教学得分的关系。dashboard 只生成本机逐人对照与配对统计，未点名的组不补分。

## 旧稿和自然语言历史的补充核对

[复现实测](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/replica02/复现核对.md)使用的原始文件是相同协议的旧 joint01 和当前 b0_fit01，均为 128 人原参考加自蒸馏。replication 读取旧判分记录，用原脚本和本地只读回放重新解析，不发网络请求。核对正文哈希时使用原始全文，核对官方请求时使用 LongTutor 自己的文本处理。首次运行 replica01 混用这两种输入并停在一致性检查，修复后按 replica02 重跑。

[历史复读方案](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/无编号历史复核.md)以 [holddeck01](../../../outputs/pa_opsd/tutor_history_claim20_20261220_r1/holddeck01/HOLD_PLAN.md) 中的 116 人为抽样框，独立复读 24 人的两份稿。这里只核对能否用事实证伪。主判和独立复读按自身清单锁定，同 key 不回写。首判材料来自 [历史断言复算入口](../tutor_history_claim20/README.md)，两份回复的题号标注频率相差很大，不能将“没有显式题号”等同于“没有错用历史”。

~~~powershell
$m='scripts.experiments.tutor_loss20'
python -B -X utf8 -m $m replication replica02
python -B -X utf8 -m $m natural selection seconddeck01 holddeck01
python -B -X utf8 -m $m natural lock secondlock01 seconddeck01 第二次读历史.tsv
python -B -X utf8 -m $m natural compare secondresult01 holdmarks01 secondlock01
~~~

复读 TSV 的首行是井号、一个空格及 view.jsonl 文件 SHA-256，之后依次为序号、D/U/V/N、原句片段、判定理由，按制表符分隔。脚本按本轮已锁材料的散列验收。[判读结果](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/secondresult01/两次判读.md)中保留了每份全文、两人次的原判和两项二分类一致性读数。实验各阶段均要求新输出标签，串联命令前先等待前一目录的 verified.json。


## 两张卡的回执

使用 `python -B -X utf8 -m scripts.experiments.tutor_loss20 receipts 新标签` 列出已落盘的运行和等待中的本机任务。正式汇总时加 `--confirmed idle21647_01 idle21592_01`，使用两张卡各自的真实空闲复核目录。顺序固定。程序核对每个远端任务、发包与回传记录、17 份续训及两张卡的空闲复核、桌面提醒证明。只离线读档，未释放平台资源。这里的无 API 仅指各 GPU 作业，既往同版教学裁判请求见 grades01。


## 十八组首答的本机复算

以下为实际标签。所有输入都已归档，重算请改输出目录名及后续输入引用，禁止覆盖既有试验。每个隐藏子进程完成且对应 verified.json 出现后再继续。锁定数学判读必须复用同题同全文的标签。独立二审不进入首判的绑定。历史原句审核文件的首行绑定 review.jsonl 的 SHA256。以下指令不访问 GPU 或裁判。

~~~powershell
$m='scripts.experiments.tutor_loss20'
python -B -X utf8 -m $m first_step firststepfinal01 b0 b1 b2 b3 b4 b5 b8 b6 b7
python -B -X utf8 -m $m history_review audit blindfinal01 sft b0 b1 b2 b3 b4 b5 b8 b6 b7 live always select brief mask placebo r0 r1
python -B -X utf8 -m $m carry stage finalnew01 blindfinal01 clock_labels01 nearendlabels01
python -B -X utf8 -m $m carry rate historyfinal01 finalnew01 末批新句.tsv
python -B -X utf8 -m $m relevance relationfinal01 historyfinal01
python -B -X utf8 -m $m placement positionfinal01 b0 b1 b2 b3 b4 b5 b8 b6 b7 live always select brief mask placebo r0 r1
python -B -X utf8 -m scripts.experiments.tutor_transfer20.compare combined01 initial01 core01 target01 classroom01
python -B -X utf8 -m $m odds oddsfinal01 initial01 core01 target01 classroom01
python -B -X utf8 -m $m recall recallfinal01 historyfinal01 combined01
python -B -X utf8 -m $m dashboard final01 historyfinal01 --labels labels_cal01 detlabels01 b1labels01 b2labels01 b3labels01 sftlabels01 b5labels01 b4labels01 livelabels01 b8labels01 alwayslabels01 b7labels01 masklabels01 b6labels01 placebolabels01 r0labels01 selectlabels01 r1labels01 brieflabels01 --placement positionfinal01 --comparison comparison01 --probe combined01 --odds oddsfinal01 --word word01
python -B -X utf8 -m $m excerpts phrasesfinal01 final01
python -B -X utf8 -m $m tables detailed02 final01 phrasesfinal01
python -B -X utf8 -m $m stability stability02 final01
~~~

[换种子](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/stability02/换种子.md)检查同一人同一种变化是否重现。只把采样种子从 42 换为 314，初始化、样本次序不变。两次各取等权减开头三倍，再对同一学生求平均，最后按当前题号重抽。第二种子没有教学评分。两次同向不代表可外推到所有随机种子。

[规定前文与公开首答](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/recallfinal01/按要求选和自己讲.md)以 [原定配对](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/换题号与真讲解.md) 串联先验提示下的选题和自然生成的断言。按同一个人、完整题号和原句哈希取已锁判读。“错题肯定”包含表扬，未必构成可证伪的陈述。查看全部结果可从[本轮摘要](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/结果.md)进入。


## 前向检查的运行目录

批处理与接入检查共用 [remote.py](remote.py) 中的 LANES，根目录限定在 outputs/pa_opsd 下的本次项目。用 `python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_tutor_loss20_transport.py` 本机复查。完整句的第一次任务 word_smoke01 已在发包前停止，保留记录。实际从 [word_smoke02](../tutor_word20/README.md) 执行，模型、名单、词元和程序均与前次准备相同。[逐文件核对](../../../outputs/pa_opsd/tutor_word20_20261220_r1/bindcheck01/verified.json)


## 两台回传与最终表格

[实际 66 项逐项记录](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/bothcards01/逐项回执.md)由 `python -B -X utf8 -m scripts.experiments.tutor_loss20 receipts bothcards01 --confirmed idle21647_01 idle21592_01` 生成。此命令仅检查已回传的凭据，不操作平台。空闲记录不代表平台释放。复算请只更换输出标签。

[最终表格](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/detailed02/逐组核对.md)使用 detailed02 标签。首次 detailed01 在查诊断时把参考屏蔽两组误认为另存了 audit.json，未导出表格。两组的同名项都在 verified.json。修正后检查 treatment、回复散列、人数、逐题参考词元与完整诊断对齐。[配对表测试](../../../tests/test_tutor_tables20.py)还覆盖了错组、错散列、技术批与缺人。

主对照只用无额外材料的首答。[同一份错稿的后半段](../tutor_bridge20/README.md)读取完全不同的训练材料，两种检查分开。
