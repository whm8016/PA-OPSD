# 首错后的 CE 与在策略自蒸馏

目标是没有备课信息的第一次教学回复。学生、冻结教师均来自同一个 420 人 SFT 快照，固定训练池 fit 128 人、57 题，开发 140 人、92 题。封存集关闭。学生主干和教师均冻结，只更新学生 LoRA。诊断和策略是固定预测输入，正文没有独立的诊断损失。评测沿用 LongTutor Content 子任务。固定教师反馈、单点 KL 和按人回退是项目设计。机制参考 [SDPO](https://proceedings.mlr.press/v306/hubotter26a.html)、[OEC](https://proceedings.mlr.press/v306/lauffer26a.html) 与 [CriticOPD 预印本](https://arxiv.org/abs/2610.20572)。[本地论文索引](file:///C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/LongTutor-论文补档/阅读索引.md)

[约定](../../../outputs/pa_opsd/correction22_20261220_r1/约定.md) · [原设计](../../../outputs/pa_opsd/correction_design_20261220_r1/设计.md) · [本轮目录](../../../outputs/pa_opsd/correction22_20261220_r1/) · [旧稿复核](../../../outputs/pa_opsd/correction22_20261220_r1/cross02/旧稿复核.md)

## 同一前缀上的监督

1. [panel.py](panel.py) 沿用核验过的 420、128、140 人清单和师生来源。固定 128 人中另有 36 份旧审核通过的首错修改，零更新比较原稿、纠正文与两种教师提醒。[historical.py](historical.py) 从完整词表重新计算同一位置的对数优势，校对过往数学错误位置和 92 份未采用稿。全组各做一次固定称呼后前向，缺标签的 92 人不构造伪正确词。
2. [train.py](train.py) 和 [learn.py](learn.py) 在远端当前权重每 4 人重采样，核对训练步、权重、原始 ID 与输入后，在本机调用 [broker.py](broker.py) 检查本批。已核验的完全相同请求复用，最初 4 人用历史同起点首步预取，到达后重新比对。存档旧审稿、批评回执、人工或 AI 复核都不会作为学生输入。密钥只在本机。专用审阅上限 436 次，开发裁判 480 次，合计最多 916 次。
3. [edit.py](edit.py) 要求逐字引文、编辑片段能在指定段唯一定位。合并字符或一个字符跨多个 token 时用逐前缀解码找覆盖边界。保留最长相同的原始 ID 前缀，改写从首个不同词开始，旧错误及后文不再强制输入。每个候选须在 [approval.py](approval.py) 复核历史、数学、拼接和代答。实质有误或证据不足的拒绝，所有人保留。
4. [loss.py](loss.py) 按有效词平均，再对批内四人平均。修改时 CE 仅监督新动作，KL 只取首个分叉，以学生自己的前文和加入依据的冻结教师进行正向 KL。未通过时分别使用完整示范加结束符的 CE、原教师沿学生整稿的 KL。混合时两项各半，无前八词额外权重。学生只得到公开题面与学情卡，梯度按每支实际位置验算。
5. [verify.py](verify.py) 复放逐步输入、纠正索引、教师提示、有效词元及归约，核对首步相同原稿、逐位直接梯度、梯度方向、参数变化、冻结教师和公开输出。部署用重载后的适配器，贪心最多 192。按人保存失败、截断、标签四分类、各类召回及混淆矩阵。技术短批不报效果。

## 复现入口

下列命令记录本次任务，标签已使用，不能覆盖。新运行先在 [__init__.py](__init__.py) 指定新根，核对最新端口、SSH 主机公钥与 GPU UUID，重新签入访问回执。GPU 传输复用项目的设备锁和无窗口进程。操作系统为 Windows，工作目录 D:/OPSD。调用前核对累计预算，不重复启动已有写入者。端口 21647 的本轮首次检查发现其他任务使用中，只记录回执并退出。

~~~powershell
$env:TUTOR20_PORT='21592'
python -B -X utf8 -m scripts.experiments.correction22.start access
python -B -X utf8 -m scripts.experiments.correction22.start panel
python -B -X utf8 -m scripts.experiments.correction22.start probe probe_smoke01 probe_fit01
python -B -X utf8 -m scripts.experiments.correction22.start historical cross02
python -B -X utf8 -m scripts.experiments.correction22.start broker prime reviewcheck01
python -B -X utf8 -m scripts.experiments.correction22.approval show reviewcheck01
python -B -X utf8 -m scripts.experiments.correction22.approval decide reviewcheck01 0Y,1I,2P,3Y
python -B -X utf8 -m scripts.experiments.correction22.start train mix_smoke02 ce_smoke02 kl_smoke02
python -B -X utf8 -m scripts.experiments.correction22.approval pending
python -B -X utf8 -m pytest -q tests/test_correction22.py tests/test_correction22_branch.py tests/test_expert21_token_audit.py tests/test_expert21.py
~~~

正式任务以 train 后接同组同编号的 fit 标签。仅在同卡技术批验证通过后放行。对 live 目录的判断命令示例为 approval decide 组名/live/批次号 决策串。必须读原始题目、历史和批评后再填，决策串中的编号是固定清单的零基索引。Y 表示通过，拒绝类别见 approval.py。目录中的 request.json、tasks.json、reviews.json、reply.json 和 sent.json 分别保存模型原稿、实际问题、外部回执、复核后指令和回传确认。使用学生、本题消息、原始采样的散列及请求协议共同判定可复用性，无法核对时拒绝复用。

## 复核入口和限制

- [inputs.py](inputs.py) 还原学生卡。每人 199 条历史先去同一时刻记录，再取有共同知识点且结果明确的记录，汇总相关数、答对数、间隔及同题型统计。分别取最近和最相似的正确、错误记录并去重。沿用原入口对可引用文字二次排除与当前题号相同的旧题。该过滤不改变之前的汇总数。部署只读公开提示和预测标签。[输入回执](../../../outputs/pa_opsd/correction22_20261220_r1/cards03/verified.json)
- [counterfactual.py](counterfactual.py) 取固定旧稿上的全词表分数，用双精度比较直接梯度方向。对新词 a、旧词 b，CE 在首个分叉上增加两者差值的幅度正比于 (1−pₐ+pᵦ)/L，L 是被监督的新词数。单点正向 KL 对应 (qₐ−qᵦ)−(pₐ−pᵦ)。它们各乘一半后方向仍可能为负。这里只对输出 logits 做局部计算，优化器更新、共享参数和自由生成另查。[复算](../../../outputs/pa_opsd/correction22_20261220_r1/direct01/verified.json)
- [revisit.py](revisit.py) 在相同公开前文复查适配器，读取本次真实的纠正位置和旧稿既有位置。首步之后各组采样不同。统计时同人的多个位置先平均，补充未触发记零的全组描述。[撤提示约定](../../../outputs/pa_opsd/correction22_20261220_r1/撤提示复核约定.md)
- [experience.py](experience.py) 复用先前独立生成的公开稿和逐稿判断，由五种预先规定的错误类型挑选提醒。排除同学生、同题、同题干簇、同结构簇或同模板的来源，至少两个独立来源才启用。对比同一份特权备课加经验或等长通用提醒，以及撤去全部特权的公开生成。[经验约定](../../../outputs/pa_opsd/correction22_20261220_r1/经验约定.md) · [来源清单](../../../outputs/pa_opsd/correction22_20261220_r1/mining03/routing.jsonl)
- [readback.py](readback.py) 按人随机混排原文，隐藏方法，只合并同一人逐字相同的回复。审阅人按[盲读口径](../../../outputs/pa_opsd/correction22_20261220_r1/盲读口径.md)将主码和附码用斜杠按回答顺序隔开，空格后给判定依据，每人一行，标准输入传给 readback mark 文件夹 起始号。lock 前不按组汇总。[compare.py](compare.py) 逐条回填，分别统计个人行为、梯度方向和配对的官方结果。
- [grade.py](grade.py) 使用项目冻结的 LongTutor Content 子任务原始脚本。validate 只回放旧回执，dry 排出待评请求，score 按同一账本评分并调用原解析，post 可只读复核。官方缺评保留，给出有效数和缺失填入 1 或 5 的上下界。四维均分和综合分分别计算。单一 AI 盲读只作排查。
- [viewer.py](viewer.py) 生成本地逐题页面，包含学生模型的原始回答、回退原因、监督位置与梯度解释。只在自己的工作区使用，不外发学习记录。用 tests/qa_correction22_page.py 在离线浏览器上核对所有选项。

## 现场审阅与补查

完整历史、旧题记录和题干以 [payload](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/joint01/payload/) 为准。按该批 tasks.json、reviews.json 还原每条建议，读完整的保留前文和新接写。核对时间、卡片证据、条件、答案、旧题过程、内部编号、标点和引导动作。候选解析不担保内容合规。每条结论由审阅者独立作出。只允许已核验的相同请求复用。

本次由 Codex 给出判断。checked 里的类别和批准时间决定是否送入训练，rationales 里的逐条说明用于查阅。早期批次按已签发的分类补写具体依据，其后先写说明再签发。[notes.py](notes.py) 封装同样的写入格式。可把 UTF-8 文本通过标准输入传给模块 notes，参数为形如 mix_fit02/live/25 的批次目录及审阅人。每个待审候选一行，依次写零基序号、分类字母、空格、证据和理由。核对打印的决策串，再对同目录调用 approval decide，禁止未经逐份核对自动批准。[decisions.py](decisions.py) 只读复算各层分母、引文位置、接写长度、疑似数字和采纳情况，保留格式失败、长度终止和未决。

[democheck.py](democheck.py) 和 [privatecheck.py](privatecheck.py) 分别取回退时的 CE 正文与冻结教师的备课示范片段。逐人按打乱顺序读后锁定，再核对真实 CE 用量。[alternative.py](alternative.py) 核对下轮可供审查的改稿，未写入训练。[influence.py](influence.py) 检查两项损失在分叉处对新旧词的作用方向，同时量化 CE 回退来源。[localmath.py](localmath.py) 在固定旧稿中另查 21 处可定位关系，缺失者在完整 128 人前向中保留。[fallback.py](fallback.py) 核验备用稿中的十处数学或条件问题和实际监督前缀，同时对 128 人复算完整备用稿的每词负对数概率。新增核对均与线上监督隔离。

[paired.py](paired.py) 生成开发与经验前向的同题三答页面。按人对齐真实输入、回答、独立打乱的复核标签、各项裁判分数和失败记录。经验前向仅有本地读稿。使用 tests/qa_correction22_paired.py 核验全部文本、筛选、翻页、断网和移动端显示。

技术短批只验证管线。复核文件位于本轮根目录的 cards03、cross02、direct01、pairedtech02、reviewtech01、influencetech01、demoaudit01、privateaudit01、alternatives02、relations01、mining03、wrong01。真实训练接入命令如下。下列标签均属本轮，复现实验另建目录。

~~~powershell
$env:TUTOR20_PORT='21592'
python -B -X utf8 -m scripts.experiments.correction22.start train mix_fit02 ce_fit02 kl_fit02
python -B -X utf8 -m scripts.experiments.correction22.start compare technical pairedtech02 mix_smoke02 ce_smoke02 kl_smoke02
python -B -X utf8 -m scripts.experiments.correction22.start decisions reviewtech01 mix_smoke02 ce_smoke02 kl_smoke02
python -B -X utf8 -m scripts.experiments.correction22.start democheck pack blindexamples01
python -B -X utf8 -m scripts.experiments.correction22.start privatecheck pack blindexcerpt01
# 分别用 readback mark 写入全部复核结论，再依次锁定并复算
python -B -X utf8 -m scripts.experiments.correction22.start readback lock blindexamples01
python -B -X utf8 -m scripts.experiments.correction22.start readback lock blindexcerpt01
python -B -X utf8 -m scripts.experiments.correction22.start democheck summary demoaudit01 blindexamples01
python -B -X utf8 -m scripts.experiments.correction22.start privatecheck summary privateaudit01 blindexcerpt01 demoaudit01
python -B -X utf8 -m scripts.experiments.correction22.start localmath freeze relations01
python -B -X utf8 -m scripts.experiments.correction22.start fallback freeze wrong01
~~~

## 续训前的公开答复与被拒改稿

[initial.py](initial.py) 复用 [tutor_transfer20 的 initial01](../../../outputs/pa_opsd/tutor_transfer20_20261220_r1/initial01/)，校验未续训的 420 SFT、公开学生输入词元、诊断、时间、题目、批量和生成参数。开发复核使用 readback devplus 把这 140 份首答混入另外三组。保留原来的 dev 入口。四者混排只影响本地读稿，起点单独记散列，不在官方评分清单中。公开输入一致不能消除原始训练池对 420 SFT 基线的影响。

通过定位的改稿不一定能用。如果接回学生旧稿仍有问题，就不会用它训练。按[退回称呼实验](../../../outputs/pa_opsd/correction22_20261220_r1/退回称呼实验.md)在已结束的组上做补充分析。先用 [reanchor.py](reanchor.py) 从 P 类记录中仅保留原称呼，拼回原改法，按采样 ID 重新找分叉。只读 status 为 read 的完整修改句及同一人的题目和学情，用标准输入传入 reanchor mark 文件夹 组名，每行依次为零基编号、字母、空格和至少五字理由。全部读完才能汇总。该路径未连接训练和教师推理。

~~~powershell
$env:TUTOR20_PORT='21592'
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m initial initial01
python -B -X utf8 -m $m balance balance01 mix_fit02
python -B -X utf8 -m $m reanchor prepare reanchor01 mix_fit02
python -B -X utf8 -m $m reanchor prepare reanchor02 ce_fit02 kl_fit02
# 逐条读新句、记录并核验各组判定后执行
python -B -X utf8 -m $m reanchor summary reanchored01 reanchor01 reanchor02
~~~

## 训练材料与实际输入的进一步核对

- [transfer.py](transfer.py) 复用 grounded42 中对公开卡片上所选旧题的判断。只取 math_card，核对训练池中的同一人、同一题、同一时间和可见正误。此处只借用它的材料检查，不引入另一轮学生模型的分数。对通过审核的接写再按[改稿中的旧题](../../../outputs/pa_opsd/correction22_20261220_r1/改稿中的旧题.md)核对。只让标准输入中的文字对应已接受目标。每行编号、字母、空格、中文理由。T 类在空格后按竖线分隔旧题号、逐字关系、逐字当前动作和理由。前后两处须能在稿中唯一定位。按三组原始切点核验。
- [four.py](four.py) 取前次同起点、同示范的两组逐题成绩作[补充比较](../../../outputs/pa_opsd/correction22_20261220_r1/四组配对约定.md)。检查原始 Content 提示和参考，评分文本先由上游脚本的 _norm_text 规范化。原始记录仍使用模型生成的原文。第一次只读核查 checkold01 使用 strip 核对，在遇到段内连续空白时中止。两组各 139 份与只去首尾空白的正文不同。改为复用上游逻辑后 [checkold02](../../../outputs/pa_opsd/correction22_20261220_r1/checkold02/verified.json) 通过，没有改写任何历史成绩。
- [review_cost.py](review_cost.py) 分开统计使用次数与实际调用。重复请求只计费一次，账本以实际发出的请求为准。回执的完成词元数不等于可见字数。原本机的请求、回执和交付时间用于描述各批等待时长，包含排队、网络、人工或 AI 复核，不能当作纯推理时间。

~~~powershell
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m four checkold02 validate
python -B -X utf8 -m $m review_cost costmix01 mix_fit02
python -B -X utf8 -m $m transfer prepare transfermix01 mix_fit02
python -B -X utf8 -m $m transfer prepare transferce01 ce_fit02
python -B -X utf8 -m $m transfer prepare transferkl01 kl_fit02
# 读完各组后通过标准输入分别交给 correction22.transfer mark 加对应目录
python -B -X utf8 -m $m transfer summary transfer01 transfermix01 transferce01 transferkl01
python -B -X utf8 -m $m review_cost cost01 mix_fit02 ce_fit02 kl_fit02
~~~

## 时间表述和可引用范围

[time_claims.py](time_claims.py) 按[约定](../../../outputs/pa_opsd/correction22_20261220_r1/时间断言.md)抽取“刚才”和“刚刚”同短句的显式题号。先把在线实际 payload 中的公开卡、预测、教师与参考包逐人核对，再用已锁定示范复核确认回退正文。两包中 115 份 content 不同，不能取参考包充当实际备用示范。脚本只在 readback lock 与 compare local 后读开发答复。运行方式为 `python -B -X utf8 -m scripts.experiments.correction22.start time_claims timeclaims01 mix_fit02 ce_fit02 kl_fit02 localdev01`。

逐题纠错页可在链接末尾写 `#mix-42`、`#ce-42` 或 `#kl-42`，同题页面可用 `#dev-1`、`#exp-1`。除跳转地址和中文显示外，程序内部的学生顺序与词元下标都从零开始。

## 一条理由在原稿的不同位置有没有用

见[原稿算式约定](../../../outputs/pa_opsd/correction22_20261220_r1/实际算式复查.md)。[live_math.py](live_math.py)逐条核对纯 KL 原稿、教师实际输入、改稿起点和局部数学对照。[live_math_gpu.py](live_math_gpu.py)对在场教师重放实际路径。四套学生权重只在相同公开输入下，读取同一人原稿的同一段前文。局部对照与改稿的候选词对在本机，由[replay_math.py](replay_math.py)从回传的完整词表读出。教师收到的原批评可能包含正确数字。没有把候选词对作为标签交给 GPU。

每人另有训练时首个 KL 位置的前向。对已通过的批评核对与当时冻结教师所存旧词对数概率一致。保存用完整路径和用同一短前文重算的差异。被拒的批评只为本项假设对照，不能计入训练采纳。新段与算式的首词不同时，文字和位置也同时变化。最初在本地试组语料，两个较长的理由没有等长通用对照，于前向前扩充不包含解题线索的句库并逐题核对完整输入词数。

~~~powershell
$env:TUTOR20_PORT='21592'
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m replay_math freeze live01
python -B -X utf8 -m $m replay_math run live01 mathcheck_smoke01 mix_smoke02 ce_smoke02 kl_smoke02
python -B -X utf8 -m $m replay_math run live01 mathcheck_fit01 mix_fit02 ce_fit02 kl_fit02
~~~

## 开发首答、起点和旧题

[三组正文和补评](../../../outputs/pa_opsd/correction22_20261220_r1/开发结果.md) · [离线对照页](../../../outputs/pa_opsd/correction22_20261220_r1/devexamples01/同题三答.html) · [选题](../../../outputs/pa_opsd/correction22_20261220_r1/卡片分析.md)

`scores01` 和 `main01` 分别是三组的官方分数与配对，`pairedold01` 复核前轮示范与本轮接写。`startpoint.py` 在原账本封账后补同输入 SFT，旧版与本版的 24 人输入、生成词元、原文和评分请求全同。116 人按本版输出再评，审稿与评分均无额外重试。原先分开的额度只在前两项固定为 376、420 后才合并。总额度 916 不变，合并实耗见 [startscore01](../../../outputs/pa_opsd/correction22_20261220_r1/startscore01/verified.json)。不要再跑本轮的计费命令。以下命令用于对照归档。

~~~powershell
$env:TUTOR20_PORT='21592'
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m compare train pairedfit01 mix_fit02 ce_fit02 kl_fit02
python -B -X utf8 -m $m readback devplus blinddev01 mix_fit02 ce_fit02 kl_fit02
python -B -X utf8 -m $m grade dry dry01 mix_fit02 ce_fit02 kl_fit02
# 按盲读口径逐人标注，先锁定，再按实际情况决定是否准予评分
python -B -X utf8 -m $m readback lock blinddev01
python -B -X utf8 -m $m compare local localdev01 blinddev01
python -B -X utf8 -m $m compare allow localdev01 三组公开正文的引导和错误等存在差异值得比较同版官方教学评分
python -B -X utf8 -m $m grade score scores01 mix_fit02 ce_fit02 kl_fit02
python -B -X utf8 -m $m compare scores main01 scores01
python -B -X utf8 -m $m four pairedold01 scores01 mix_fit02 ce_fit02 kl_fit02
python -B -X utf8 -m $m wording wording01 localdev01 demoaudit02 mix_fit02 ce_fit02 kl_fit02
python -B -X utf8 -m $m opportunity prepare source01
# 按打乱的 masked.jsonl 顺序，以标记和文字理由写入 opportunity mark source01 起始编号
python -B -X utf8 -m $m opportunity lock source01
python -B -X utf8 -m $m opportunity summary sourcecheck01 source01 wording01
python -B -X utf8 -m $m startpoint dry startdry01
python -B -X utf8 -m $m startpoint score startscore01
python -B -X utf8 -m $m readout devexamples01 localdev01 - scores01 startscore01 sourcecheck01
python -B -X utf8 -m $m scorelinks links01 startscore01 devexamples01
~~~

[readout.py](readout.py) 在已有界面加入起点评分、评语与复核后的旧题选择。卡外题不曾随本轮提示进入模型。[scorelinks.py](scorelinks.py) 从每人五个分数复算四维和综合分，核对原文复核与分数变化的方向。未拿分数调整判定。页面的技术验收覆盖 140 人、560 条答复的正文、评语、分数、选择、过滤和历史，包含窄屏。初次只显示开发集时，测试试图点隐藏的切换按钮，改为单模式时核实当前页后复核。评分不受影响。

## 两轮原文的复读

[结果与不一致处](../../../outputs/pa_opsd/correction22_20261220_r1/两轮原文.md) · [离线同题页面](../../../outputs/pa_opsd/correction22_20261220_r1/repeatcheck01/两轮原答.html#dev-19) · [网页验收](../../../.codex_tmp/correction22_repeat_qa01/verified.json)

[reread.py](reread.py) 先复核配对来源，对 140 人、每人 4 份答复隐藏组名和分数，随机换序。读前约定与标记见[两轮原文约定](../../../outputs/pa_opsd/correction22_20261220_r1/两轮原文约定.md)。读完锁定，全体与文字、含图子组分别算出数学、教学和历史指标。[repeat_check.py](repeat_check.py) 对照前轮两次与本轮首次的原记录，保留全部分歧，不以复读覆盖旧标记。新增模型调用、训练、评分为零。

~~~powershell
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m reread prepare blindrepeat01
# 按顺序读隐藏材料，沿用 readback mark，以每人的标签和证据写入
python -B -X utf8 -m $m readback lock blindrepeat01
python -B -X utf8 -m $m reread summary repeat01 blindrepeat01
python -B -X utf8 -m $m repeat_check repeatcheck01 repeat01
python -B -X utf8 tests/qa_correction22_repeat.py outputs/pa_opsd/correction22_20261220_r1/repeatcheck01 .codex_tmp/correction22_repeat_qa01
~~~

页面用本地 Chromium 离线验证，按人比对原文、评语和标签，并检查 1280、390 两种视口、筛选和直达链接。结果目录只新建，复跑请更换相应标签。

## 固定同一个词，比较蒸馏方向

[换方向的结论](../../../outputs/pa_opsd/correction22_20261220_r1/换方向.md) · [可拖动的权重对照](../../../outputs/pa_opsd/correction22_20261220_r1/lens01/一个词的三种方向.html#fit-60) · [实现审阅](../../../outputs/pa_opsd/correction22_20261220_r1/审阅.md)

[directions.py](directions.py) 复用 probe_fit01 的 128 人零更新前向。在原有 36 份改稿的分叉和其中 6 份的局部，以双精度直接求导并对全部词表检查公式，复现 direct01 的正向结果。比较反向与 JS 的原生梯度和调整到同一范数后的方向。只对有审核接写长度的 36 份给出混合方向。保持学生输出分数独立，不重新前向，不估算参数更新后的成绩。[lens.py](lens.py) 将原始 ID、引文、教师条件和逐词导数绑定到本机单文件页面。只显示稿件次序和题目，不展示学生账号。

~~~powershell
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m directions directions01
python -B -X utf8 -m $m lens lens01 directions01
python -B -X utf8 tests/qa_correction22_lens.py outputs/pa_opsd/correction22_20261220_r1/lens01 .codex_tmp/correction22_lens_qa01
~~~

[方向测试](../../../tests/test_correction22_directions.py) 包含中心差分、符号、交换公式、冻结条件、相同分布和并列。[第 25 次测试](../../../outputs/pa_opsd/correction22_20261220_r1/tests25/test.log) 里有一个测试把相同向量重缩放后的双精度值要求到完全相等，实际相差 1.1×10⁻¹⁶。测试改为绝对误差 1×10⁻¹⁴，未改计算、1×10⁻¹⁰ 的持平阈值或旧回执。[第 26 次](../../../outputs/pa_opsd/correction22_20261220_r1/tests26/test.log) 184 项通过。

## 逐处复算、权重和队列

- [movement.py](movement.py) 复用现有 [weights_review.py](../tutor_harness20/weights_review.py)，挂载本机回传的三个技术批、三个正式批和同一初始权重。逐一核对 196 个 2BA 的有效变化、392 个原始张量、所有步的哈希衔接、首步重现和各组间距离。[回执](../../../outputs/pa_opsd/correction22_20261220_r1/movement01/verified.json)
- [retained.py](retained.py) 逐人核对 384 份稿中的 48 次实际采纳，复用正式运行的 ID、前缀、教师、方向与分词。重放之后按[约定](../../../outputs/pa_opsd/correction22_20261220_r1/逐处回看约定.md)比较无提示的起点和最终学生。纯 CE 时的教师分布只供检查。[十条数学改稿](../../../outputs/pa_opsd/correction22_20261220_r1/首错实际学什么.md)
- [launch.py](launch.py) 默认等待闲卡，已有独立实验锁。多人共用指定卡时，仅限这五项前向可显式使用项目 [ship.py](../study_cards/math_teacher/ship.py) 的 wait_card 参数。原入口会在同一进程给立即启动模式使用单卡锁，若在该版本上再用 wait_card，可能同时请求同一个锁两次。因此 [shared.py](shared.py) 在绑定主机之前保留原排队函数，运行时使用绑定后的同一 SSH、SCP、主机记录与工作区。脚本依次获得单卡锁、实验锁和项目锁，拿锁后核对 UUID、空闲显存和 GPU 进程，训练入口不在白名单。仅延长排队监控时间，GPU 超时和模型输入未改变。验证见 [离线装包测试](../../../tests/test_correction22_shared.py)与[隐藏 SSH、SCP 往返](../../../outputs/pa_opsd/correction22_20261220_r1/line01/verified.json)。
- [190 项本地测试](../../../outputs/pa_opsd/correction22_20261220_r1/tests28/test.log)覆盖标签、引用、分词、梯度、真实权重、回看和调度。该次离线测试没有运行其他项目的训练。

~~~powershell
$env:TUTOR20_PORT='21592'
$m='scripts.experiments.correction22.start'
python -B -X utf8 -m $m movement movement01
python -B -X utf8 -m $m retained cuts01
python -B -X utf8 -m $m shared line01
~~~

## 首答实验一页版

[一页 PDF](../../../outputs/pa_opsd/correction22_20261220_r1/brief01/首答一页.pdf) · [开发结果与原文](../../../outputs/pa_opsd/correction22_20261220_r1/结果.md) · [核对记录](../../../outputs/pa_opsd/correction22_20261220_r1/brief01/verified.json)

[brief.py](brief.py) 从已核验记录读取人数、分数、区间和实际受监督的词。排版使用 [brief.html](brief.html) 和离线 Chromium。单页仅说明首次回答这项实验。核对脚本用 PDFium 重读，检查一页 A4、关键数字、示例与输入文件摘要，存放渲染预览。下列第二步要等第一步日志有排版尺寸并成功后执行。需要 Playwright、Chromium、pypdfium2 与 Pillow。

~~~powershell
python -B -X utf8 -m scripts.experiments.correction22.start brief brief01
python -B -X utf8 tests/qa_correction22_brief.py outputs/pa_opsd/correction22_20261220_r1/brief01
~~~

## 汇总核对

[evidence.py](evidence.py) 在本机重新读已归档的输入、回传包、LoRA、正文评分、原答与隐藏组别的标签。用同一份起点的公开 token 和上游诊断逐人核对三组，再从四个分数独立重算，不把综合分加进平均。检查项目内相对链接及已发布页面的编号范围，网络链接只作为参考。链接文件随目录更新会换摘要，旧回执说明当时版本。第二次完成主结果核对的快照记录了 [527 个文件](../../../outputs/pa_opsd/correction22_20261220_r1/evidence02/files.json)和 [8 次真机回传](../../../outputs/pa_opsd/correction22_20261220_r1/evidence02/verified.json)。第一次在解析桌面 file URI 时中断。训练和评分均未重跑。

~~~powershell
python -B -X utf8 -m scripts.experiments.correction22.start evidence evidence02
~~~

[补充测试](../../../tests/test_correction22_evidence.py)会故意替换题号、输入、次序、分数复用状态、原文、标签或删除某人的输出，验证程序能拒绝错配。连同原有测试，[本机 208 项通过](../../../outputs/pa_opsd/correction22_20261220_r1/tests29/test.log)。

## 北邮连接中断与本机独立复核

三组正式训练、140 人原始回复、评分、短批回传和 36 份旧改稿的原概率均在北邮 4090 D 上完成。新增的 128 人提醒对照在 21592 失联，最后看到公开条件 48 人。连续 83 次未取得状态，两次独立检查均无法连接。只停止了本次已经核明身份的本机轮询，远端运行与释放状态未知。[中断记录](../../../outputs/pa_opsd/correction22_20261220_r1/experience_fit03/interrupted.json) · [原短批](../../../outputs/pa_opsd/correction22_20261220_r1/experience_smoke03/verified.json) · [本机复核约定](../../../outputs/pa_opsd/correction22_20261220_r1/本机前向约定.md)

本机另建实验。用 [materialize.py](../tutor_twins/materialize.py) 恢复缺失的 Qwen2.5-7B-Instruct 公开权重，按已登记版本核对 [全部九个文件](../../../outputs/pa_opsd/correction22_20261220_r1/localbase01/verified.json)。复用 [tutor_twins 的本机环境与分块读入](../tutor_twins/local.py)。本机使用 RTX 5060 Laptop、torch 2.7.0+cu128、transformers 4.57.1、peft 0.17.1、bitsandbytes 0.48.2 和 accelerate 1.11.0。若虚拟环境不含 torch，程序从本机已核对的 uv 缓存加载该版本。可用环境变量 OPS_LOCAL_PYTORCH 指定对应缓存目录。

- [desk.py](desk.py) 为本机入口。启动器沿用项目命名，日志名中的 21592 只来自旧的环境变量。运行位置以每项的 local_launch.json、payload/bind.json 和 result/platform.json 为准。本机启动器禁止远程调度，使用离线 Python 子进程和本地设备互斥锁。每次重新核对输入、权重、控制程序和启动设备。生成后在本机制作归档，并重新读取每个文件比较摘要，回执标示 offline。
- [desk_boot.py](desk_boot.py) 使用原代码包。加载 4 位 NF4 双量化与 BF16，核验 196 个投影和两份互相独立的 420 SFT、每份 392 个参数张量。[desk_generate.py](desk_generate.py) 为减少显存占用按每批四人、每段 128 词元预填充和每 80 个位置分块计算前馈层。把最后一个提示词留给 generate，核对完整输入、位置、掩码、缓存、贪心 192 和结束标识。
- [desk_check.py](desk_check.py) 保留原北邮核验程序，以同机重新计算的 128 人旧稿作为补查和撤提示的参照。[desk_mirror.py](desk_mirror.py) 调用原实际前文复查，另用独立的 420 SFT 副本在相同位置重算目标词的全词表对数概率及最高分词。保留与北邮当步教师记录的数值差。不同设备从未混作同一对照的多个条件。
- [输入清单核对](../../../outputs/pa_opsd/correction22_20261220_r1/localtest02/verified.json) · [本机 228 项测试](../../../outputs/pa_opsd/correction22_20261220_r1/tests30/test.log)。4 人技术记录不报告教学效果。

### 本机回放顺序与输入锁

历史标签用于定位本次产物，复跑应保留原目录并用新编号。每一行通过无窗口入口启动一个进程，输出进程号和日志。下行依赖上一行的核验完成，不能把多行同时送入显卡。正式组要求相同编号的四人技术批通过。本机补充关系与撤提示使用 probe_fit51 作数值参照。若整套另换编号，须在新版本里同步锁定这份参照。实际重跑只走本机离线 CUDA，不读取 API 密钥。

~~~powershell
$m = 'scripts.experiments.correction22.start'
python -B -X utf8 -m $m desk run experience_smoke51
python -B -X utf8 -m $m desk run experience_smoke52
python -B -X utf8 -m $m desk repeat experience_smoke51 experience_smoke52
python -B -X utf8 -m $m desk run experience_fit51
python -B -X utf8 -m $m replay_math freeze live02
python -B -X utf8 -m $m desk preflight localtest03
python -B -X utf8 -m $m cue freeze cueplan01
# 在 cue 的正式结果生成前锁定数字和运算符的分组
python -B -X utf8 -m $m digits prepare digitplan01
python -B -X utf8 -m $m desk run mathcheck_smoke52
python -B -X utf8 -m $m desk run mathcheck_fit52
python -B -X utf8 -m $m cue run cue_smoke51 cueplan01 mathcheck_fit52
python -B -X utf8 -m $m cue run cue_fit51 cueplan01 mathcheck_fit52
python -B -X utf8 -m $m digits check digitcheck01 digitplan01 mathcheck_fit52 cue_fit51
python -B -X utf8 -m $m cueview build cueview01 cueplan01 cue_fit51
python -B -X utf8 -m $m desk run fallback_smoke51
python -B -X utf8 -m $m desk run fallback_fit51
python -B -X utf8 -m $m desk run probe_smoke51
python -B -X utf8 -m $m slot slot01 desk run probe_fit51
python -B -X utf8 -m $m slot slot02 desk run relation_smoke51
python -B -X utf8 -m $m slot slot03 desk run relation_fit51
python -B -X utf8 -m $m slot slot04 desk run revisit_smoke51 relation_fit51
python -B -X utf8 -m $m slot slot05 desk run revisit_fit51 relation_fit51
~~~

- [技术批 51 收尾失败](../../../outputs/pa_opsd/correction22_20261220_r1/mathcheck_smoke51/run.log)由全冻结与初始适配器标记检查的先后顺序造成。原始[程序快照](../../../outputs/pa_opsd/correction22_20261220_r1/auditfix01/)与[首次输入](../../../outputs/pa_opsd/correction22_20261220_r1/live01/verified.json)均保留。修订版重建的 [live02](../../../outputs/pa_opsd/correction22_20261220_r1/live02/verified.json)必须和初版的输入及对照逐字节相同，两版代码分别验哈希。原正式训练与开发得分保持不变。
- [cue.py](cue.py) 和 [cue_gpu.py](cue_gpu.py) 实现[关系提醒对照](../../../outputs/pa_opsd/correction22_20261220_r1/关系提示约定.md)。[清单](../../../outputs/pa_opsd/correction22_20261220_r1/cueplan01/verified.json)在相应数学复放前锁定。128 人核对教师为学生提供监督的第一处位置。22 处可测对照均复用采样词元，单独预测第一词时不读候选，随后随机对调两种续写的存放位置，强制读取原词和改后词，检查等长输入首行一致，剔除填充。查看页由 [cueview.py](cueview.py) 从原稿与验证后分数导出。其他 6 条数学建议保留未配词的原因。
- [positions.py](positions.py) 只读当时真实的反向传播和梯度归约记录。三组 128 人共 512 条非零分支，19 条混合改稿同时保留 KL 与 CE 的逐词范数和序列范数。详见[核查表](../../../outputs/pa_opsd/correction22_20261220_r1/权重怎么读.md)、[分支来源复算](../../../outputs/pa_opsd/correction22_20261220_r1/deposit01/verified.json)和[254 项回归](../../../outputs/pa_opsd/correction22_20261220_r1/tests36/test.log)。
- [expstep.py](expstep.py) 在独立打乱和锁定三组首答后，沿用相同的判读，核对去掉目标错误后能否给出有据的指导。沿用 [wording.py](wording.py) 的条件与 [time_claims.py](time_claims.py) 的窄时间规则。处理生成结果时用实际两种停止词，不能仅凭长度 192 判定截断。见[补充阅读口径](../../../outputs/pa_opsd/correction22_20261220_r1/经验补充约定.md)。
- [desk_receipt.py](desk_receipt.py) 核对六组本机完整任务及独立进程技术批，另列同一提示在两台机器的差异。[deposit.py](deposit.py) 汇总正式回传、补充提示、盲读、开发成绩、源码、Word 与图表证据。每组都有单独的 verified.json、原输入和逐题结果。

### 冻结模型前向后的离线核对

以下为本轮实际编号。每次复算用新文件夹保留旧产物，先做盲读并锁定全部人，再由读出程序联接。只回看本次库存时可直接读[判读原始行](../../../outputs/pa_opsd/correction22_20261220_r1/blindexp01/marks.jsonl)、[三组核对](../../../outputs/pa_opsd/correction22_20261220_r1/经验结果.md)和[卡片回顾](../../../outputs/pa_opsd/correction22_20261220_r1/成功旧题.md)。程序不改生成、权重或评分。带哈希锁的输入组若更换版本，需在独立目录重新核对后绑定对应输入。

~~~powershell
$m = 'scripts.experiments.correction22.start'
python -B -X utf8 -m $m readback exp blindexp01 experience_fit51
# 从标准输入按打乱后的顺序送全部 128 行标签与依据
python -B -X utf8 -m scripts.experiments.correction22.readback mark blindexp01 1
python -B -X utf8 -m $m readback lock blindexp01
python -B -X utf8 -m $m compare local localexp01 blindexp01
python -B -X utf8 -m $m expstep expstep01 localexp01
python -B -X utf8 -m $m readout examples01 localdev01 localexp01 scores01 startscore01 sourcecheck01
python -B -X utf8 -m $m card_pairs prepare allcards02
# 每行一档、一空格和理由。实际分两批，分别从 1 和 21 起写
python -B -X utf8 -m scripts.experiments.correction22.card_pairs mark allcards02 1
python -B -X utf8 -m scripts.experiments.correction22.card_pairs mark allcards02 21
python -B -X utf8 -m $m card_pairs lock allcards02
python -B -X utf8 -m $m permitted permitted01 allcards02
python -B -X utf8 -m $m permitted_check cardcheck01
~~~

[card_pairs.py](card_pairs.py) 检查全卡和原八种排序。训练第 45 人同一事件有重复记录，第 116 人展示的题 2422 因同题干簇被原排序排除。[第一版](../../../outputs/pa_opsd/correction22_20261220_r1/allcards01/failure.json)在打包时被拦下。[permitted.py](permitted.py) 从两组真实输入中取名单，在相同题号、时间、正误与卡片位置上逐人核对。保留无成功题、缺图、相隔过久、只有错题可借等情形。[permitted_check.py](permitted_check.py) 检查先后两次题面判断不一致是否会改变解释。分题计数只用于分析，没有将判读反向作为教师的检索特征或标签。

### 排队、同词回放与短续写

所有示例按本轮编号留档。start 返回的是隐藏进程的 PID 和日志路径，每条命令分别执行。等待前一进程退出并核对本组 verified.json 后再启动下一项。[slot.py](slot.py) 在[共用显卡锁](../main24/desk.py)内只运行一个已计划的离线前向。显卡忙时不抢占。每次排队单独保存 queued、acquired 与 done 或 failed，算力任务自身的 payload、日志和回执仍在原编号。首次直接执行时因另一任务持锁在创建输出前被拒，详见[启动记录](../../../outputs/pa_opsd/correction22_20261220_r1/slot00/blocked.json)。重试不可覆盖已启动的任务。

[digits.py](digits.py) 从 128 人里固定 22 个可定位的数学纠正，其中 8 个数字或运算符，重算两条分支的概率。[directions.py](directions.py) 对冻结的全词表读数算正向、反向 KL 和 JS 的局部导数。[retained.py](retained.py) 对 48 份实际采纳的修改比较起点与最终权重。[desk_receipt.py](desk_receipt.py) 比对同机技术批、完整回放与跨机器差异。原本训练和主对照都沿用北邮回执。

~~~powershell
$m = 'scripts.experiments.correction22.start'
python -B -X utf8 -m $m directions directions02 relation_fit51 mathcheck_fit52
python -B -X utf8 -m $m retained cuts02 revisit_fit51
python -B -X utf8 -m $m desk_receipt localproof01 experience_smoke52 experience_fit51 probe_fit51 relation_fit51 revisit_fit51 fallback_fit51 mathcheck_fit52
~~~

[grow.py](grow.py) 预先锁定完整的采样前文、最高分词、七种条件及题目和判据，见[短续写约定](../../../outputs/pa_opsd/correction22_20261220_r1/短续写约定.md)。首次打包因 3 份训练 KL 路径在数学位置前截断而失败，保留[首次回执](../../../outputs/pa_opsd/correction22_20261220_r1/growplan01/failure.json)。修复后使用原始完整采样稿，重叠部分核对一致。原来没在该处算过带理由 KL 的，不能标成受过该监督。

[grow_gpu.py](grow_gpu.py) 不再附加候选词。沿用每种输入本身的首词最大值，最多再写 23 个词元。只检验固定前文的下一步，和完整开发首答的 192 词元协议分开。[growread.py](growread.py) 逐人去重、隐藏条件、锁定判断后再复原顺序。P 表示局部关系正确，E 为明确错，U 为信息不足。按打乱后的每一个不同片段写一个字母，空格后写逐项理由，用竖线隔开。每次从下一人起写。锁定前不能解盲。

~~~powershell
$m = 'scripts.experiments.correction22.start'
python -B -X utf8 -m $m grow prepare growplan02
python -B -X utf8 -m $m slot slot06 grow run grow_smoke51 growplan02
python -B -X utf8 -m $m slot slot07 grow run grow_fit51 growplan02
python -B -X utf8 -m $m growread prepare growblind01 grow_fit51
# 从标准输入读取判读。一次键入全部或按当前起始行分批传入
python -B -X utf8 -m scripts.experiments.correction22.growread mark growblind01 1
python -B -X utf8 -m $m growread lock growblind01
python -B -X utf8 -m $m growread result growblind01 growcheck01
~~~

### 复算原旧稿的绝对偏好

[preference.py](preference.py) 对齐[两次旧稿前向](../../../outputs/pa_opsd/correction22_20261220_r1/差距缩小.md)的 128 人和 36 个明确改写。逐处核对词元偏移、全词表分数、原始采样 ID 及两段指定续写的分母，输出覆盖 128 人的两份逐人 JSONL。只读旧档案，正负翻转与改进计数分别给出。首词用已存原始 logits 相减。旧稿和改稿各按自己的长度计算平均对数概率。整步的分差须从非正变正才记作改稿新占优。

~~~powershell
python -B -X utf8 -m scripts.experiments.correction22.start preference preference01
~~~

### 对照页和交付复核

[stepview.py](stepview.py) 从已锁定的逐段结果复算各组计数，校验判据、文字、首词和标签后，将 154 个片段写入[离线逐题页](../../../outputs/pa_opsd/correction22_20261220_r1/stepview01/同前文七种接法.html)。原始记录保存在 [growcheck01](../../../outputs/pa_opsd/correction22_20261220_r1/growcheck01/verified.json)。隐藏条件只发生在阅读和锁定过程中，交付页显示实际分组。[stepview_check.py](stepview_check.py) 用本地独立的无头 Chromium 和断网环境核验 390、1280 两种宽度的全部 22 种选择与组别、原文、判读标签、理由、导航和横向溢出。使用已安装的 Playwright，不连接用户浏览器。

~~~powershell
$m = 'scripts.experiments.correction22.start'
python -B -X utf8 -m $m stepview stepview01
python -B -X utf8 -m $m stepview_check stepview01 stepqa01
~~~

上述编号为本次已有档案，不得覆盖。代码变更后先复测，再用 [evidence.py](evidence.py) 读取训练与评分的逐人原始回执，检查本地文档和图表跳转，最后用 [deposit.py](deposit.py) 核对冻结权重、显卡、更新、短续写、已锁定的判断与文档。交付检查只读已经发布的 V9、结果与原始训练产物，写入独立校验目录，不重新训练、生成或调用 API。

~~~powershell
$m = 'scripts.experiments.correction22.start'
python -B -X utf8 -m $m evidence evidence03
python -B -X utf8 -m $m deposit release deposit02 evidence03 localproof01 cueview01 tests44
~~~

[测试日志](../../../outputs/pa_opsd/correction22_20261220_r1/tests44/test.log) · [训练与评测审阅](../../../outputs/pa_opsd/correction22_20261220_r1/审阅.md) · [V9 增页](../../../outputs/pa_opsd/correction22_20261220_r1/研究路线增页.pdf) · [校验程序和发布回执](../../../outputs/pa_opsd/correction22_20261220_r1/delivery01/)
