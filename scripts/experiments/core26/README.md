# 复用旧稿来拆分首错监督和教育特权信息

[本轮结果](../../../outputs/pa_opsd/core26_20261221_r2/结果.md) · [同一学生的八份首答和评分理由](../../../outputs/pa_opsd/core26_20261221_r2/view01/首答对照.html) · [全部对照及区间](../../../outputs/pa_opsd/core26_20261221_r2/tables01/全部结果表.md) · [审阅与限制](../../../outputs/pa_opsd/core26_20261221_r2/审阅.md) · [第 72 人的真实损失](../../../outputs/pa_opsd/core26_20261221_r2/第72人怎样训练.md)

**复用入口已改到第二轮。** [逐人看六组监督和训练原稿](../../../outputs/pa_opsd/core26_20261221_r2/trace03/128份材料核验.html) · [事后补查的四份薄弱证据](../../../outputs/pa_opsd/core26_20261221_r2/选项复核.md) · [128 份当次材料与证据](../../../outputs/pa_opsd/core26_20261221_r2/audit02/materials.jsonl) · [15 份修订](../../../outputs/pa_opsd/core26_20261221_r2/audit02/changes.jsonl) · [教师前向](../../../outputs/pa_opsd/core26_20261221_r2/前向核查.md) · [修订后的复测约定](../../../outputs/pa_opsd/core26_20261221_r2/复测约定.md)

第一轮第 73 人的完整示范写错了所选底边对应的高。原稿、旧梯度与未完成的教学分仅作排查，已关闭第一轮付费入口。[历史运行](../../../outputs/pa_opsd/core26_20261221_r1/) · [冻结设计](../../../outputs/pa_opsd/core26_20261221_r1/plan.json) · [128 人逐条核验](../../../outputs/pa_opsd/core26_20261221_r1/audit_view01/128份材料核验.html) · [评价标准](../../../outputs/pa_opsd/core26_20261221_r1/判读约定.md) · [文字题核对表](../../../outputs/pa_opsd/core26_20261221_r1/math01/文字题核对表.md)

目标是提高无特权的第一次教学回答。研究一保留 EPI-OPSD，研究二保留独立验证和关检索继承两步。本轮只检验研究一的材料和训练对照。历史纠正由已有 DeepSeek 审稿、项目复核和数学核对形成。反馈思想借鉴 SDPO，错误定位借鉴 Critic OPD、OEC，先生成再纠正的训练问题与 SCoRe 相关。本轮没有实现 SCoRe 两阶段强化学习，也没用上述论文原仓库训练。具体实现复用本项目冻结快照、在策略采样、梯度钩子和 LongTutor 评分入口。[本地论文阅读索引](file:///C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/LongTutor-论文补档/阅读索引.md)

## 组别

|组|CE 来自哪里|同源教师看到什么|比较目的|
|---|---|---|---|
|raw|关闭适配器，无更新|不使用|Qwen2.5-7B-Instruct 原始权重|
|B0|420 人监督微调快照，无更新|不使用|续训起点|
|B1|复核完整示范|不使用|完整示范续训|
|B2|复核完整示范|公共输入和备课|整段正向 KL 对照|
|B3|能定位时只学改正片段|不使用|只改监督目标|
|B4|同 B3|公共输入和备课|有 KL 时改监督目标|
|B5|同 B1|同 B2 加旧稿核对理由与事实|完整示范上测教师反馈|
|B6|同 B3|同 B5|同时使用两项改动|

输入、目标、掩码、教师消息和可见的候选均见 [第二轮 data02](../../../outputs/pa_opsd/core26_20261221_r2/data02/)。6 个续训组均从同一 SFT420 出发。训练人数固定 128，来自 420 训练池，不因审稿失败剔除。首错涉及 29 人，其他 99 人回退完整示范且不添加反馈。29 份旧稿是先前同一道题、同一人的历史生成，不能推断本次在线稿犯了同样的错。教师额外文字明确区分旧稿和当前稿。人名中的学生是学习者。蒸馏中的学生是 7B 导师模型。

- 调用与样本核查见 audit.py、demo.tsv、correct.tsv。前向和训练材料都不需要新 API。公开输入为当前题、截至作答前提取的学情卡、预测诊断和指定策略。教师另有数学切入、教学线索、引导问题和可引用历史范围。完整示范从 12 份首版及 116 份复核库存构建，作题意替换和少量文字修订。完整示范不等于原始 DK 输出。第一轮首错片段取 28 份原建议及 1 份删去无证据能力断言的建议，第二轮再修订 3 人。教师理由和事实是复核后整理的文字。
- 正向 KL 的学生与教师使用相同在线回复前缀。采样温度 0.8，top-p 0.95，上限 192，保留采样停止词元。对全部回复位置取均值，分布温度 1，不加开头权重。完整 CE 包含 EOS。局部 CE 沿旧 7B 原始前缀预测经复核的替换片段，旧前缀权重为零，片段不补 EOS，不学整篇修订稿。教师从不向学生提供 DK 词表概率。联合组每人 CE 和 KL 各占一半，纯 CE 组系数为 1。各人等权，每 4 人一次 AdamW，学习率 5×10⁻⁵，权重衰减 0，裁剪 1，种子 42，32 步。只更新默认 LoRA。
- 实际循环见 gpu.py、learn.py。共用经固定散列验证的 code.zip，使用其中的 study_cards/plan_a/warm、content_opsd.logits、bridge_opd.sample，以及 main24/learn.py 中的 forward_kl、traced、check_logits_grad。旧目录仅提供降低 MLP 峰值的通用函数，未执行动作集训练。每条检查送进模型的输入是提示加回复去尾，预测从提示最后一位开始。每步核对实际梯度、相同输入教师不动、学生更新，另将保存权重重新加载后比对指纹和输出。检查见 checks.py、training_check.py、review.py。
- 先有四人短批验收。各短批输出与优化器均不带入效果实验。开发集 140 人，同序、12 人一批、贪心解码、最多 320 词元。保留空答和截断。外置四分类无新增监督，复用预测做诊断单项离线复核。数学与历史在隐藏组别后逐题判读。官方 Content 子任务独立管理，只复用模型、评分器、配置、学生与输入完全一致的评分，不能用旧条件总体均分。

## 第一轮运行记录

从 D:/OPSD 调用。下表是已用标签和入口。所有运行必须另建目录，已有收据只读。复现时为整轮另设根目录和相应依赖标签，未核对当前北邮实例、哈希和队列前不要发起 GPU 命令。命令前缀为 python -B -X utf8 -m scripts.experiments.core26.start，实际参数如下。

~~~text
audit audit02
build data02
remote check access01
remote run p0_short01 p0_full01 b0_short01 raw_short01 b0_full01 raw_full01
probe p0_full01 probe01
remote run b6_short01 b2_short01 b3_short01 b4_short01 b5_short01 b1_short01
eval index index03
eval preview dry05 raw_full01 b0_full01
readout trace base_trace01 raw_full01 b0_full01
~~~

在 build 后、remote check 前单独运行 python -B -X utf8 -m scripts.experiments.core26.plan 冻结设计。补充的零更新错句核查看 python -B -X utf8 -m scripts.experiments.core26.span span01，文字核查表用 python -B -X utf8 -m scripts.experiments.core26.math_check math01。两者只处理本机已有结果。短批、完整运行每项均独立保留 payload、bind、日志、回传散列和实测结果。eval index 与 preview 只在本地核对匹配，不初始化云端裁判。

## 追加的核验与完整对照

在相同根目录依次记录。GPU 只使用 `remote run` 的单次队列，训练完成后自动收取本组产物并核验，核验通过才交给下一组。遇到本地断线按同一作业收取，已启动的训练禁止重复发起。四人短批只验技术，不能作为模型效果。

~~~text
review short_check01 raw_short01 b0_short01 b1_short01 b2_short01 b3_short01 b4_short01 b5_short01 b6_short01
remote run b6_full01 b2_full01 b3_full01 b4_full01 b5_full01 b1_full01
readout trace interim_trace01 raw_full01 b0_full01 b2_full01 b6_full01
readout trace interim_trace02 raw_full01 b0_full01 b2_full01 b3_full01 b4_full01 b6_full01
eval preview preflight01 raw_full01 b0_full01 b2_full01 b3_full01 b4_full01 b6_full01
~~~

以下是独立本机模块，命令前缀为 `python -B -X utf8 -m scripts.experiments.core26.`，后面紧接模块名和参数。Windows 本机入口通过 subprocess 的 CREATE_NO_WINDOW 调用，设置 PYTHONHASHSEED 为 0。每项另存该次的标准输出和错误日志。结果目录内的 `verified.json` 或 `binding.json` 给出输入与输出指纹。原题与历史核查在看到完整八组逐人首答前单独登记，不向训练和推理添加任何题库信息。以下命令只使用已保存的本机材料。

~~~text
boundary boundary01
corpus reusable01
weights weights_short01 short
inventory inventory01 dry05
numbers numbers01 raw_full01 b0_full01 b2_full01 b3_full01 b4_full01 b6_full01
links pack links02
links seal links02
figures prepare figures01
figmath figure_math01 figures01
~~~

`links pack` 与 `links seal` 之间，先根据 [公开历史的判读约定](../../../outputs/pa_opsd/core26_20261221_r1/历史机会核对.md)查看卡片，在 `links02/part*.tsv` 按一基序号、关系类型、旧题号和说明填表。[图题补充口径](../../../outputs/pa_opsd/core26_20261221_r1/原题补核约定.md)对应 `figures.py` 和 `figmath.py`。核对当前题时仅访问开发题号指向的 XES3G5M 本地元数据，验证题型、题面、选项及图片指针。图中线段和道路为人工转录，代码只复核转录之后的运算。原定的 86 人文字题表不改。

[核查记录](../../../outputs/pa_opsd/core26_20261221_r1/审阅.md) · [拿第 72 人逐位置说明](../../../outputs/pa_opsd/core26_20261221_r1/第72人怎样训练.md) · [第一轮临时复用稿，已停用](../../../outputs/pa_opsd/core26_20261221_r1/reusable01/materials.jsonl) · [原题与附图](../../../outputs/pa_opsd/core26_20261221_r1/figures01/图题核对表.md)

## 第二轮复测和审阅入口

实际入口为 `python -B -X utf8 -m scripts.experiments.core26.corrected`。它为子进程设置独立根目录 `outputs/pa_opsd/core26_20261221_r2/`，置顶验证修订记录、第一轮收据与冻结计划，并以无窗口模式运行。下列是可定位脚本和依赖的调用参数。已运行的标签不能覆盖重跑，切勿按整段批量提交。先核对每一步的回执。文件名里的 short 指四人一次更新，仅作实现检查。full 指本次预实验的 128 人，不是正式 420 人对比。

### 材料与零步检查

~~~text
repair freeze
repair reuse
boundary boundary01
remote check access01
remote run p0_short01 p0_full01
probe p0_full01 probe01
span span01
study study01
notes audit_view01
eval index index03
eval preview dry01 raw_full01 b0_full01
~~~

[归档的首轮回查](../../../outputs/pa_opsd/core26_20261221_r1/referents01/verified.json)来自 `referents.py` 和逐人核查的 `referents.tsv`。复测从首轮的 `audit02`、`data02`、`referents01`、同题的 7B 逐词元预测和原始部署数据读取。[审阅](../../../outputs/pa_opsd/core26_20261221_r2/审阅.md)列出可用于训练的字段、实际时间边界、错误和未决部分。`repair freeze` 核实改动后冻结材料和设计。`repair reuse` 只复用未更新的 raw、B0。新一轮 `data02/fit.jsonl` 为监督和采样入口，`p0.jsonl` 用于教师前向，`dev.jsonl` 用于无特权首答。原始审稿不得直接拼入教师消息。

### 真实短批与固定 128 人

~~~text
remote run b6_short01 b2_short01 b3_short01 b4_short01 b5_short01 b1_short01
review short_check01 raw_short01 b0_short01 b1_short01 b2_short01 b3_short01 b4_short01 b5_short01 b6_short01
weights weights_short01 short
patch_check patch_short01 short
remote run b6_full01 b2_full01 b3_full01 b4_full01 b5_full01 b1_full01
review full_check01 raw_full01 b0_full01 b1_full01 b2_full01 b3_full01 b4_full01 b5_full01 b6_full01
weights weights_full01 full
patch_check patch_full01 full
receipt receipt01
tables training training_table01
numbers numbers02 raw_full01 b0_full01 b1_full01 b2_full01 b3_full01 b4_full01 b5_full01 b6_full01
~~~

短批顺序为训练序号 73、39、78、80。先核对教师前向预先指定的比较，再核第 73 人改过的几何句对应的有效位置、三条局部监督的旧前缀梯度、同一前缀上的教师 KL、学生 LoRA 的更新、教师不变和复载输出。回传文件由 `remote`、`execute` 和 `idle` 核验。所有组按同一名单、预算、种子处理。教师信息的独立作用主要看 B6−B4 以及 B5−B2，主方案与普通 OPSD 比较看 B6−B2，直接监督基线看 B6−B3。与其它组比较时应考虑监督范围和 CE 系数的变化。

### 同一人同一回答的复用

~~~text
readout build blind01 raw_full01 b0_full01 b1_full01 b2_full01 b3_full01 b4_full01 b5_full01 b6_full01
labels prepare blind01 labels01
trajectory pack exposure01 b2_full01 b4_full01 b5_full01 b6_full01
eval preview dry02 raw_full01 b0_full01 b1_full01 b2_full01 b3_full01 b4_full01 b5_full01 b6_full01
inventory inventory01 dry02
budget budget01 dry02 inventory01
~~~

`labels.py` 仅对同一开发样本、公开题面和历史完全一致、可见回复逐字相同的记录沿用原判读。保留旧标注及原因，另用新的匿名顺序读变化的回复。逐人表和图题表按[判读协议](../../../outputs/pa_opsd/core26_20261221_r2/判读约定.md)及[原题补核](../../../outputs/pa_opsd/core26_20261221_r2/原题补核约定.md)分别锁定。第 128 人敏感性检查源于第一轮，所有主表仍保留该人。

教学评分按北邮 deepseek-v4-flash 与固定 LongTutor 原评分函数生成的请求精确匹配。`prior.py` 校验前轮账本，不引入 IC 评分。`budget` 只核算和冻结，不能调用。第一轮已发 326 次，上限按两轮合并。先列齐 8×140 个位置，再对需要的新请求去重。余量不足时只覆盖预设的 raw、B0、B2、B3、B4、B6，仍按全部 140 人统计。若主对照也可能超限，不发新请求。`settle` 是另行显式启动的唯一新调用入口，逐次写入 content/calls。`eval finish` 使用原评分器重放，未齐的组不填均分。诊断仍是固定外置预测的四分类离线复核。

### 备课、历史陈述与更新核对

~~~text
prep scan prep01
reference scan reference01
prep confirm prep01 prep_check01
reference confirm reference01 reference_check01
branches branches01
~~~

前两项是本地输入清点。后三项依赖全部续训收据。分别在训练回传的词元上复查教师的备课和学生的直接目标。最后一项只查看四个蒸馏组前 12 人，前两批还没有可用首错，第三批第一次出现，核对同一轮学生回复上 CE 与 KL 两路的位置和梯度。只对照保留的词表梯度范数，不能推出哪个词的概率增加。详见[教师提示](../../../outputs/pa_opsd/core26_20261221_r2/教师看到了什么.md)和[旧题直接监督](../../../outputs/pa_opsd/core26_20261221_r2/旧题监督.md)。

### 判读、回放与汇总

以下入口使用固定的题目范围和上游版本。这里给出依赖顺序，执行状态以具体目录、调用账本和回执为准。

~~~text
recap check recap_test01 dry01
trajectory finish exposure01
consistency blind01 consistency01
rating finish blind01 ratings01
figures finish figures01 blind01 ratings01 figure_rates01
links after links02 ratings01 opportunity01
supplement supplement03
crosscheck make blind01 forms01
eval finish score01 dry02
account account01 dry02 score01
recap finish recap01 dry02 score01
changes changes01 ratings01 score01
viewer view01 ratings01 score01 figure_rates01 opportunity01
tables outcomes tables01 score01
~~~

`settle` 仅在已完成预算冻结后可显式提交，区别于其它只读或本地封装。旧稿与当稿在 `exposure01/part*.tsv` 判读。开发集逐词回复在匿名 `blind01/part*.tsv` 和 `picture*.tsv` 判读，标注完成之后才能核对一致性、锁定并恢复组别。复用第一轮的完全相同记录时，进一步核对 `labels01/same.jsonl` 中的原始说明。中间进度和账本禁止向判读者显示逐人分数。双人表只作为未来人工验证工具，生成、试填和恢复测试都不产生有效人工结果。

项目的比较数字为四项等权平均，另列裁判直接给的 `overall_score`。不能把二者混用。`recap.py` 读取已核对的固定 Content 字段，用原始 `compute_ai_tutor_eval_metrics.py` 的续读功能重算人数和四舍五入到一位小数的五个均分。断开模型后端，限定完全恢复的样本，不输出未满组的均分。该入口不报告记忆、诊断或 ROUGE，不把首答专项比较称作官方全任务评测。四分类诊断另按本地离线口径检查。

### 训练实例和评分前的额外复核

`example72 example01` 依赖训练与权重回执，检查实际第 18 批的第 72 人。只将真实回复用于说明训练信号。`spot blind01 spot01` 在匿名判读填齐之后、锁定以前运行，列出需要看上下文的数字等式和缺少可用成功经历的表扬。按[补查约定](../../../outputs/pa_opsd/core26_20261221_r2/补查算式约定.md)读完原话后再执行一致性检查。21 日首轮算式检查的乘除优先级问题由单测发现并在判读前修复。[本地测试](../../../outputs/pa_opsd/core26_20261221_r2/tests08/pytest.log)

### 评分中断、复用与恢复

以上为归档后的本地复查入口。评分发起和恢复沿用同一核算目录，执行时调用过 `settle grade01 dry02` 与 `settle grade02 dry02`。这是两次历史入口，不能当成例行复查命令。第一次程序因更新中断，229 个请求已登记，含 220 份有效、6 次连接异常、3 次未看到响应。复核进程退出、互斥锁释放、现有分数和已返回文件后，按同一 [content_budget.json](../../../outputs/pa_opsd/core26_20261221_r2/content_budget.json) 仅继续缺项。成功记录不得重复发出。旧轮累计 326 次一并核算。所有教学回复由同一模型版本、相同 LongTutor 协议读取，未补齐的组不做均值推断。

### 固定首答的补充核查

下面是第二轮实际使用的相对入口。每次复算要指定独立目录，有明确输入标签的地方继续保留上游档案。不得直接重放付费入口。按实际依赖在查看教学评分合并结果前，先冻结数学、历史、首步、同题记录及附加分析。复核只读现有训练和评测数据。

~~~text
quality quality01
sensitivity sensitivity01
patterns prepare mentions01
patterns run mentions01 patterns01
sequence prepare order01
sequence lock order01
sequence finish order01 sequence01
accord prepare accord_inputs01
parent parent01
neighbors neighbors01
outcome outcome01
inspection trace03
added_teacher offline plus_inputs01
~~~

- `quality` 对照起点选项、本轮实际标注和备课。只读 [实际训练文件](../../../outputs/pa_opsd/core26_20261221_r2/data02/fit.jsonl)，另存[四名学生的备选修改](../../../outputs/pa_opsd/core26_20261221_r2/quality01/alert.jsonl)及[全 128 人的备选输入](../../../outputs/pa_opsd/core26_20261221_r2/quality01/candidate_only.jsonl)，没有做新的训练。`sensitivity` 另查含糊表扬、历史证据和边界数学表达。
- `patterns` 以 `mentions01` 的补充判读复核旧题提及和长度。`sequence` 从 `order01` 读取何时首次出现可用步骤，保留前后改判依据。读数都独立于主表。匿名判读档案含手动逐条填写的记录，准备新空表不产生判读。
- `parent` 从实际 SFT420 标签和已保存的批次梯度追踪方括号旧题号。`neighbors` 按可用事件核对每个编号。`outcome` 的 [switch.tsv](switch.tsv) 每行是人序号、旧题号、按匿名顺序逐回复的标记和依据。C 和 W 是明确说答对或答错，M 为可定位但未明确正误，Q 为询问，U 为不确定所指，短横表示未指这道题。按当前题与旧题的题号、题面双重匹配。配对数和人数分开报告。[详细结果](../../../outputs/pa_opsd/core26_20261221_r2/题号来源.md)
- `inspection` 从已审核的逐人材料把六组 CE 目标、掩码、师生提示、采样回复、梯度记录和附加复核连在一起。合计 768 人次，其中 512 份在线稿，参数更新 192 次。最初尝试误含零步 B0，已改为仅 B1 至 B6。[最终界面复核](../../../outputs/pa_opsd/core26_20261221_r2/trace_qa03/verified.json)包括两种宽度各六组乘 128 人，另核对 13 份示范截断、3 次同错、4 份薄弱证据和 33 份同秒引用。只生成本机 HTML，不启动服务。
- `accord` 固定六个评分组后，检验同一个人的数学错误和可用提示是否能被四维均分及独立总体分区分。`added_teacher` 保持直接学习文字相同，补查普通备课的 OPSD 相对纯 CE 的变化。二者均为事后分析。最终合并先要有 `score01`、`account01` 和 `recap01`。使用 `accord finish accord_inputs01 accord01` 与 `added_teacher finish plus_inputs01 plus01`。保留全体样本与原有的严格子集，没有增加评分。

### 完成评分与归档

第二轮在 2026 年 12 月 22 日核对完毕。两轮合计登记 942 次评分请求，含中断时无回执的 3 次，未新增示范、纠正或诊断请求。六个主要组的 840 个位置中，228 个来自历史评分，8 个是六组内重复，另有 604 个不同输入取得成绩。原始 7B、B0、B2、B3、B4、B6 均为 140/140。B1 仅 5 人和 B5 仅 10 人有可复用的成绩，未用部分成绩比较。

[请求明细](../../../outputs/pa_opsd/core26_20261221_r2/account01/attempts.jsonl) · [上游正文回放](../../../outputs/pa_opsd/core26_20261221_r2/recap01/verified.json) · [同题换组明细](../../../outputs/pa_opsd/core26_20261221_r2/changes01/) · [教学评分与数学判读](../../../outputs/pa_opsd/core26_20261221_r2/accord01/教学分与数学.md) · [同一监督目标加入 OPSD](../../../outputs/pa_opsd/core26_20261221_r2/plus01/加入OPSD.md) · [页面核对](../../../outputs/pa_opsd/core26_20261221_r2/preview_qa03/verified.json) · [原稿及新增页核对](../../../outputs/pa_opsd/core26_20261221_r2/office01/verified.json) · [65 项本地测试](../../../outputs/pa_opsd/core26_20261221_r2/tests15/pytest.log)

下列是两步归档的历史调用。前一步依赖锁定判读、完成的主比较、补充对照和页面回执。后一步在已有研究路线报告和阶段汇报原稿更新后查结果、输入、源代码、文档、链接和运行记录。两步均无远程请求。命令标签限小写。Windows 上参数 `deliveryppt01` 已核对指向磁盘中的 [deliveryPPT01](../../../outputs/pa_opsd/core26_20261221_r2/deliveryPPT01/verified.json)。

~~~text
python -B -X utf8 -m scripts.experiments.core26.corrected summary summary01
python -B -X utf8 -m scripts.experiments.core26.corrected closeout archive01 delivery01 deliveryppt01
~~~

首轮材料问题和两次评分过程按原样保留。用于后续研究的修订候选见 [quality01](../../../outputs/pa_opsd/core26_20261221_r2/quality01/)。未用候选再训练。仅检验部署条件下的首答，未运行 420 人正式实验，未使用封存集，也未验证经验继承。
