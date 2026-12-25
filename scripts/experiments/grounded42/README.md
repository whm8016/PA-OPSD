# joint42 起点下什么示范和教师信息有用

## 12 月 21 日首轮交付

[结果](../../../outputs/pa_opsd/grounded42_20261220_r1/结果.md) · [逐人原稿、备课和首答](../../../outputs/pa_opsd/grounded42_20261220_r1/pair05/逐人对照.html) · [监督和更新核对](../../../outputs/pa_opsd/grounded42_20261220_r1/审阅.md)。六组首答均已评分。七种备课条件的前向与训练分开记录。补充过程提醒的技术小批在北邮断连前处于排队状态，后续命令是预定步骤，运行前先查回执。不要在新实例直接重发旧批次。

已交付的首轮可从仓库根目录直接执行 `python -B -X utf8 scripts/experiments/grounded42/receipt.py`。入口只用 Python 标准库，读取保存的逐条评分、掩码边界、词元概率、报告归档和本地链接，不发网络请求。仅在需要另存复算证明时追加尚未用过的目录名，如 `receipt02`。

以下是首轮使用的离线顺序。沿下文 compare、styles、phrases、context_check、reread 生成本次比较目录后执行。重跑时各输出用独立新名，保留原目录和输入名。逐人页面的评语证明必须属于同一次比较，不能借用其他目录的证明。此处没有读入第二轮前向和正误读取结果。

```powershell
$m = 'scripts.experiments.grounded42'
python -B -m "$m.teacher_use" probe_fit01 check01 inspect01
python -B -m "$m.teaching_case" check01 casebase01
python -B -m "$m.reasons" pair05 opinions05
python -B -m "$m.explore" pair05 check01 - opinions05
python -B -m "$m.check_view" pair05 visual01
python -B -m "$m.attest" pair05 attest05
python -B -m "$m.tables" pair05 attest05
python -B -m "$m.availability" pair05 opinions05 evidence05
```

## 同题换人检查

[同题两问约定](../../../outputs/pa_opsd/grounded42_20261220_r1/同题两种问法约定.md) · [57 对候选](../../../outputs/pa_opsd/grounded42_20261220_r1/contrastprep01/两种开场.md) · [独立核验](../../../outputs/pa_opsd/grounded42_20261220_r1/timing01/verified.json)。从项目根运行 `python -B -m scripts.experiments.grounded42.two_questions contrastprep02` 可独立重建 128 人输入。运行 `python -B -m scripts.experiments.grounded42.two_read check timing02` 会从原始训练消息重算条件，核对最初归档的 contrastprep01。前者保留上游七组数据，另存两类各五种教师提示。后者仅作 CPU 复查，无 GPU 训练或前向。relation 组用真实学生采样和示范，depth 组用[两种不同的第一问](first_questions.tsv)。测深浅时保留公开卡、只增数学关系与一个百分数，比较两种百分数下的相对偏好。只有拿到相应的完整回传后才执行 two_read 的两组结果汇总。

[原计划与报告](../../../outputs/pa_opsd/grounded42_20261220_r1/同题换人能说明什么.md)。在项目根目录运行 `python -B -X utf8 -m scripts.experiments.grounded42.history_swap historyswap02` 可复算原学生预测模型的条件交换，不更新参数。首次归档为 historyswap01。独立检查用 `python -B -X utf8 -m scripts.experiments.grounded42.history_check historycheck02`，固定读取最初的 historyswap01 和原始训练历史，不读新的开发作答。复算后比较 summary、verified 中的核心数值，归档时间和输出目录可不同。两个步骤均只用本机 CPU。

2026-12-20。本轮研究独立答出小学数学第一条教学提示。沿用 [joint42 首次续训](../dk_joint42/README.md)的起点、学生输入、固定教师、官方 Content 子项，封存集不参与。每个需要更新的组从同一份 3.191071 学生接续 128 人。开发集固定 140 人，不用于经验提取。对照、完整分母、额外诊断和结果放在[本轮目录](../../../outputs/pa_opsd/grounded42_20261220_r1/)。请先读[预案](../../../outputs/pa_opsd/grounded42_20261220_r1/预案.md)、[长度补充](../../../outputs/pa_opsd/grounded42_20261220_r1/长度补充.md)、[编号更正](../../../outputs/pa_opsd/grounded42_20261220_r1/编号复核.md)、[读稿约定](../../../outputs/pa_opsd/grounded42_20261220_r1/逐份读稿约定.md)及[教师干预约定](../../../outputs/pa_opsd/grounded42_20261220_r1/教师干预约定.md)。

## 对照怎样解释

|内部名|训练正文|给教师的信息|对应比较|
|---|---|---|---|
|start|已完成 SFT420 和联合 420|不再训练|复用 3.191071|
|a|原有专家稿|旧版备课|复用 3.171429|
|b|115 篇旧 DeepSeek 稿和 13 篇回退|旧版备课|复用 3.296429|
|rawce|同 b|仅用 CE|b 减 rawce 测旧稿上把一半 CE 换成在线 KL 的变化|
|clean|审过的修订稿|同 b|clean 减 b 测换稿整包变化|
|cleance|同 clean|仅用 CE|clean 减 cleance 测修订稿上的蒸馏贡献|
|trim|旧稿完整句前缀，总长度匹配修订稿|同 b|保留问题、句序和结束位置差异的辅助对照|
|math|同 clean|原备课加核准数学关系、第一问|math 减 clean 只增教师数学提示|
|state|同 clean|再加严格在先的记录统计和使用建议|state 减 math 测教师的新增学生状态|
|evolve|同 clean|基于 state 改写历史选择指令并加入经验|通过训练内前向检查后再测完整组合|
|process|同 clean|只在原经验未达门槛时备选，使用题对和过程提醒|与 evolve 合计最多续训一组|

实际生成和可用性以每次 `verified.json` 为准。b 与 rawce、clean 与 cleance 保持起点、样本顺序和 32 次优化更新相同。所需计算量不同。所有混合组的固定教师是 420 SFT 快照。DeepSeek 仅产出文字或担任语义评分模型，本轮无外部逐词蒸馏。两条 CE 学生侧只给公开信息。正文和 EOS 每人先取均值、再对 4 人取平均。混合组另一半为学生线上采样路径的全词表正向 KL，前 8 个位置权重 3、其余为 1，除以权重和。没有直接监督诊断、策略或独立的理由字段。固定诊断及策略由外部给定。学生独立贪心生成，至多 192 个词元。数据按原 LongTutor 版本和上游 Content 的四维、独立总体分分别归档。题号聚类重抽 20,000 次，种子 42。

## 重建与离线核查

在 D:/OPSD 运行。输入、输出固定哈希，已写路径只核查，新的运行、重试和比较请用新的目录和后缀。现有 `revision` 和 `content` 账本不得清空。全新研究用独立根目录。以下命令均为本机核对，读取已保存的批次、调用与逐稿审阅。

```powershell
$m = 'scripts.experiments.grounded42'
python -B -m "$m.teach" prepare
python -B -m "$m.targets" clean math
python -B -m "$m.state"
python -B -m "$m.cohort"
python -B -m "$m.links"
python -B -m "$m.adapt"
python -B -m "$m.trim"
python -B -m "$m.verify" rawce_smoke01 rawce_fit01
python -B -m "$m.readout" finish blind01
python -B -m pytest -p no:cacheprovider -q tests/test_grounded42.py tests/test_dk_joint42.py
```

- [teach.py](teach.py) 只读取训练集参考与按题号、题面、选项对齐的 XES 原题，三个解析问题在发稿前更正。每份原稿、旧示范、题库解析、DeepSeek 可见回复和 [targets.py](targets.py) 最终监督分别保留。review 表是 Codex 的逐份修改，包含措辞及教学顺序优化，编辑数不代表原文错误数。修订稿和原稿同时改变长度、措辞、引证习惯和数学提示，不能把全部差异归给某个方面。
- [state.py](state.py) 逐人重建时间边界。只取严格早于当前时刻的作答，每个题面簇取首批，排除当前题面簇。末三次按时间而非三条记录计。数学标注覆盖不全，零条同构记录只表示未检出。另用 [links.tsv](links.tsv) 做训练内题对标注，登记每一种可以直接讲清楚的联系。它依赖人工式阅读，不能当作全库可自动迁移的算法。未匹配的题不强行类比。
- [adapt.py](adapt.py) 只提取旧 B 训练时写出的失误。逐人排除相同学生、同题、同题面簇或同数学切入点，保留触发与来源。旧题匹配优先级不读取修订稿。七种教师输入只在 128 人训练集合内比较。换人的条件只换同题的统计文字，不得用于训练。对比经验和等词元普通提示，另比较取消强制成功回顾并给出核准联系这一组合。
- [probe.py](probe.py) 把真实采样中的核对片段定位在原词元序列上，未命中和不确定均保留。目标为末个带问号的句子，两份没有问号的取最后的提问指令。对每段用相同真实前文，比较每词元对数概率后按人平均。批次前四人保留全词表核查。离线 `python -B -m "$m.probe" prepare` 锁定边界。`transfer` 核对训练内前向结果并决定是否冻结一次经验训练输入。

## 启动流程和评测

以下为原批次调度方式，涉及 GPU 或 API。运行前核实当前端口、公钥、设备和队列，按项目约定通知。Windows 使用 [start.py](start.py) 隐藏窗口，连接复用已验证的逐卡锁。调度器按顺序执行，不能跳过真实更新短批或在另一路抢同一张卡。

```powershell
python -B -m "$m.start" teach run
python -B -m "$m.start" run 21592 rawce_smoke01 rawce_fit01
python -B -m "$m.start" run 21592 yield_first clean_smoke01 clean_fit01 cleance_smoke01 cleance_fit01
python -B -m "$m.focus" prepare
python -B -m "$m.demo_trace" trace01
python -B -m "$m.link_recall" freeze linked01
python -B -m "$m.start" probe run probe_smoke01 probe_fit01 focus_smoke01 focus_fit01
python -B -m "$m.transfer" probe_fit01 check01
python -B -m "$m.alignment" probe positions01 probe_fit01 check01 signals01
python -B -m "$m.focus" score probe_fit01 focus_fit01 check01 focuscheck01
python -B -m "$m.teaching_case" focuscheck01 case01
$root = 'outputs/pa_opsd/grounded42_20261220_r1'
$choice = (Get-Content "$root/focuscheck01/stats.json" -Raw -Encoding utf8 | ConvertFrom-Json).decision.train
$additional = @()
if ($choice) { $additional = @(($choice+'_smoke01'), ($choice+'_fit01')) }
python -B -m "$m.start" run 21592 math_smoke01 math_fit01 state_smoke01 state_fit01 @additional trim_smoke01 trim_fit01
python -B -m "$m.start" judge baseline
python -B -m "$m.start" judge dry dry01 rawce
python -B -m "$m.start" judge score score01 rawce
```

- 训练沿 [run.py](run.py) 进入哈希锁定的 [deterministic.py](../dk_joint42/deterministic.py)、[gpu.py](../dk_joint42/gpu.py)，再调用 [learn.step](../dk_teacher128/learn.py) 或 [train_ce.step](../paper21/train_ce.py)。纯 CE 组在这里使用整篇稿和全 1 掩码。Start 命令仅代表进程启动，回传压缩包、逐文件哈希、激活权重、共同输入、首步哈希、梯度和冻结检查通过后才承认实际完成。
- [judge.py](judge.py) 复验同协议的旧分，逐项核对同一学生、正文、金标、消息摘要、原始裁判输出和上游解析。新任务合并最多 1,000 次，改稿 128 次，Content 最多 872 次含重试。未评分组不补造数据。官方依据原始 `eval_ai_tutor.py` 和 `compute_ai_tutor_eval_metrics.py` 的 Content 子项，不等同于端到端的全任务跑分。复用原诊断，诊断单项离线复核不调用裁判。
- [readout.py](readout.py) 的 build 以新目录和组名初始化读稿，show 显示打乱组别后的内容。每行按序号、空格隔开的判读标签、判据说明写入制表符分隔文件，finish 锁定并核对 140 人。只能作单次 AI 辅助读稿，不能替代独立教师复核。
- [compare.py](compare.py) 的参数是新归档目录和新增组名。始终追加原 start、a、b。保留未判、空输出、题面交叠、差异敏感性与成对区间。[styles.py](styles.py) 只记录字面特征。以 `python -B -m "$m.explore" pair01` 生成本地 [对照页](../../../outputs/pa_opsd/grounded42_20261220_r1/pair01/逐人对照.html)，`python -B -m "$m.check_view" pair01 visual01` 在无网络的独立页面验收。

## 训练集补充核查

[选题与监督复核](../../../outputs/pa_opsd/grounded42_20261220_r1/选旧题与监督核查.md)有实际输入、对照和局限。以下目录均为已有运行，不能直接覆盖。每次复跑用新目录，后续核查指向对应的新产物。LongTutor 的训练稿、旧题与时刻以冻结的本地输入为准。这里不重新训练，不调用评测服务。

```powershell
python -B -m "$m.alignment" train positions01
python -B -m "$m.retrieve" make long01
python -B -m "$m.retrieve" show long01 1 25
python -B -m "$m.retrieve" finish long01
python -B -m "$m.long_check" long01 longv01
python -B -m "$m.references" refs01
python -B -m "$m.trace_ce" ceaudit03
```

- [retrieve.py](retrieve.py)选出 8 种条件下的第一题。所有候选排序先落盘。show 仅提供题对，不揭示来源、正误或组别。每对按序号、判据和理由写入 note*.tsv。finish 绑定输入并计算结果。复现本次读稿须先逐字核对 masked.jsonl 及其顺序，再用原有标签文件。[long_check.py](long_check.py)独立计算全部余弦与排序。
- [references.py](references.py)在以上结果锁定后，用专家教学正文和诊断理由中的显式编号作补充核验。[trace_ce.py](trace_ce.py)分别核对公开卡与教师、实际正文和直接梯度。含原始报告列入过的卡外风险。早期失败位于 ceaudit01、ceaudit02 及同名日志，未发送训练任务。
- [alignment.py](alignment.py)的 train 子命令核查前 8 个词元的位置、正文末问与历史题号。[experience01](../../../outputs/pa_opsd/grounded42_20261220_r1/experience01/)的 audit*.tsv 按编号、类型、原句片段、理由填写。核准后禁止改动。probe 子命令另需指定 positions01、完成核验的前向目录、transfer 归档和新报告目录。比较同一路径上预测旧片段的教师对数概率及相应词元的理论梯度变化，不能替代对学生更新的实测。

## 经验与公开记录的补充核对

[过程提醒补充](../../../outputs/pa_opsd/grounded42_20261220_r1/过程提醒补充.md)在任何教师前向返回前确定。[focus.py](focus.py)复用锁定的训练事件和风险类型。根据同一批其他人的历史错误来源，核准一条特定的过程提醒，并补上相同词元数的普通提醒。不能按当前稿的标签选择提醒。原七组输入仍在 experience01，补充组在 focused01，两次只读前向的原备课组须逐人逐词一致。合并后 focuscheck01 可直接交给 explore。原方案优先，若两套门槛都未过，不选经验续训。两个训练内比较都不读取开发分数。

[正误读取约定](../../../outputs/pa_opsd/grounded42_20261220_r1/正误读取约定.md)使用给定题号及指定句首的独立前向。先核验实际学生适配器，再读公开提示、成对互换一对正误后的测试副本。每道题两种说法，每个候选一个词元。估计脚本按人等权，题号聚类，同时保留逐记录的真实命中数与分母。lookup02 新增备选组名检查，输入、标签、GPU 程序均与 lookup01 逐字节相同。该探针不训练，不调用 API，不把人为替换给任何主评测组。

```powershell
$all = @('rawce','clean','cleance','math','state')
if ($choice) { $all += $choice }
$all += 'trim'
python -B -m "$m.recall" prepare
python -B -m "$m.start" recall run recall_smoke01 recall_fit01 start a b @all
python -B -m "$m.recall_eval" recall_fit01 recallsummary01
python -B -m "$m.link_recall" linked01 recallsummary01 linkedresult01
python -B -m "$m.opening" opening02 start a b @all
python -B -m "$m.compare" final01 @all
python -B -m "$m.styles" final01
python -B -m "$m.phrases" final01
python -B -m "$m.context_check" final01
python -B -m "$m.reread" final01
python -B -m "$m.reasons" final01 opinions03
python -B -m "$m.explore" final01 focuscheck01 recallsummary01 opinions03
python -B -m "$m.availability" final01 opinions03 evidence02
python -B -m "$m.check_view" final01 visual01
python -B -m "$m.attest" final01 audit01
```

各条 start 命令静默返回进程号和日志，依赖前一项的命令只在其回传验收完成后执行。正式比较前先锁定各组盲读结果并依据账本完成评分。[context_check.py](context_check.py)离线重建官方消息，核实参考稿可见性。[phrases.py](phrases.py)检查“刚才”等时间表达。[reread.py](reread.py)对照前后两次判读。[attest.py](attest.py)独立用双精度 QR 复算学生权重变化，复核输入、首批和各项分母。输出包含原始作答与训练样本，只作本地研究。

## 复算公开数据来源和交付数值

[原始作答边界](../../../outputs/pa_opsd/grounded42_20261220_r1/原始作答能查到什么.md)在只看题号与正误以前，还检查了已经发布的原始序列是否与本批样本逐人逐条一致。[origin.py](origin.py)仅按本批训练和开发用户取对应记录，复核连续 200 次问答的时间、顺序、题号与结果。没有用原有 199 条以外的任何答案做模型输入。`test_quelevel.csv` 是 XES 原题级表的文件名。

```powershell
python -B -m "$m.origin" origin01
python -B -m "$m.tables" final01 audit01
python -B -m pytest -p no:cacheprovider -q tests/test_grounded42.py tests/test_dk_joint42.py
```

[tables.py](tables.py)从 compare、context_check、phrases 与 attest 已核准记录生成配对全表和交付核对表。[idle.py](idle.py)校验本次所有回传文件与设备状态。使用 `python -B -m "$m.start" idle check idle01` 先确认设备和队列。仅在没有其他会话排队、没有待跑作业时才以独立目录运行 remind，提醒用户到北邮平台操作。程序不执行关机、释放或网页操作。

[opening.py](opening.py)在锁定修订稿两组首答的人工式读稿后，单列“你做对过[题号]”句式和“小同学，刚才你在”这一开头。对照部署时的卡与严格在先的完整记录检查正误，保留重复答题有对有错的情形。它只刻画一种具体措辞。不能用未命中数倒推出回答准确率或另作模型筛选。

[reasons.py](reasons.py)读取裁判接口随分数返回的公开评语并逐条核对。3.191 起点来自已冻结的存档。其他分数依次匹配人、实际评分消息摘要与最终有效评分。首答展示页中可切换方向，对比官方分数和本地“有效且没有三类事实问题”判据结论相反的例子。此处没有再次调用裁判。若没有教师和正误探针，执行 `python -B -m "$m.explore" pair03 - - opinions02`。

[availability.py](availability.py)根据专家稿显式引用的旧题号，分别检查全可见、只能查到同刻、严格在先但未展示和未标号四类。看到前两组修订稿成绩后做的描述性复核，另附 86 份文字题逐人的官方分数和本地第一步判读分歧。保留完整统计，不能用其替换主分。

[teaching_case.py](teaching_case.py)选取修订稿联合训练第 34 人第 9 批的一次真实训练样本，分别从示范第 53 至 61 个词元、在线采样第 18 至 25 个词元核对前文、监督位置和直接梯度。另用同前文重新前向的冻结教师，展示选定词的条件概率。该记录不含学生的全词表分布，不能用单词概率计算出训练时的 KL，也不能从梯度范数推断符号。

## 单进程前向与原句回查

[start.py](start.py) 对 `probe run` 和 `recall run` 使用 [dispatch.py](dispatch.py)，在同一次调度中复用相同目录、端口和显卡的桥接对象，避免对已编译的逐卡锁再次读源码。各批仍执行原来的排队、短批复现、回传和内容核对。分开运行时，已核验的短批可以直接供同编号正式任务使用。交接检查按回执验证 `opsd-bupt/runs/adaptive_项目/批次`，不替用户操作平台。

[demo_trace.py](demo_trace.py) 校验旧稿和修订稿分别有无在线监督。对旧稿两次阅读都标为无据个人过程的 17 段，检查分词范围和两种损失中直接 CE 的梯度。另保存本轮训练采样身份、时点和首个证据问题。[link_recall.py](link_recall.py) 在公开卡前向前绑定旧题行号，先按实际首句确定回查对象，后续只沿已有输出查同一条记录。两项都不会修改模型、调用裁判或根据开发集错误调整经验。

## 共享显卡已有队列的本轮实际入口

12 月 20 日 23:14 以前，本地轮询需要所有远端候补都消失才能入场。持续有新任务登记，导致轮询 4 小时仍未上传。确认本控制器尚在等待、无 SSH 或 SCP 子任务、无上传物后，只停本地 [184415 轮询](../../../outputs/pa_opsd/grounded42_20261220_r1/switch01/verified.json)，保留原包。改用 [line.py](line.py) 顺序加入 [ship.launch](../study_cards/math_teacher/ship.py) 已有的 `wait_card` 队列，保留按卡、实验、共享锁各一次。每份作业启动前在锁内复核 GPU 身份、余量和计算进程。先运行隐藏窗口测试，身份、SHA 和回执一致后才进入队列。每批回传后运行原有验证，未通过不发下一批。发布的 worker、训练目标、教师、读出输入和短批要求不变。用下面的入口代替上方相应 GPU 启动命令，两种入口不同时使用。

```powershell
python -B -m "$m.start" line check line01
python -B -m "$m.start" line runs line01 probe_smoke01 probe_fit01 focus_smoke01 focus_fit01
# 继续执行 transfer、alignment、focus 和 teaching_case。按上方记录计算 $additional。
python -B -m "$m.start" line runs line01 math_smoke01 math_fit01 state_smoke01 state_fit01 @additional trim_smoke01 trim_fit01
# $all 与上方一致。检查实际训练组和回传摘要后执行。
python -B -m "$m.start" line read line01 recall_smoke01 recall_fit01 start a b @all
```

[隐藏窗口实测](../../../outputs/pa_opsd/grounded42_20261220_r1/line01/verified.json)同时记录运输脚本哈希。调度脚本变动须重新验证并用新目录。队列只等待本轮获得许可的 21592，不会触发平台的停机或释放。

## 补充教师前向的本地准备和真机验证

[两类输入清单](../../../outputs/pa_opsd/grounded42_20261220_r1/contrastprep01/verified.json)和[技术小批、完整批输入打包](../../../outputs/pa_opsd/grounded42_20261220_r1/strictpack01/verified.json)均为本地准备，未上传运行。以下第一行只读首轮核验结果，写新的干跑目录。接下来的 start 命令须在平台确认端口、设备、队列、旧作业回传以及当前 GPU 安排之后使用。此入口继承 line 所绑定的设备，不能在实例变更后直接重用。补充作业在原计划作业之后。对照的 128 人与此前相同，不进行优化和开发评测。

```powershell
$m = 'scripts.experiments.grounded42'
python -B -X utf8 -m "$m.two_batch" stage strictpack02
# 在原实例恢复、旧批次回传后先做 SSH 与 SCP 无窗口和新代码绑定检查。
python -B -m "$m.two_batch" start check line71
# 仅在上一条完成且有 verified.json 后用同一组文件。
python -B -m "$m.two_batch" start runs line71 relation_smoke01 relation_fit01 depth_smoke01 depth_fit01
# 仅在四个归档均通过原始 probe.verify 后执行。
python -B -m "$m.two_read" relation_fit01 depth_fit01 tworead01
```

保持验证过的原始 probe_gpu.py、boot.py 和 code.zip。对这两组新输入另验两个目录名、五种条件、同一教师与完整数据哈希，并在新的通信回执中包含新增代码及输入摘要。短批通过后才能上传完整批。若换卡后旧条件逐词不等，不能把新旧两机概率混合计算，必须在同一设备重新得到成对数据。当前核验只覆盖 CPU 输入、数值方向、队列入口绑定、单元测试和原七组真机结果。

## 12 月 21 日同端口更换显卡后的入口

原端口的 [focus_smoke01](../../../outputs/pa_opsd/grounded42_20261220_r1/offline01/unreturned.json) 只有等待记录。归档保留发包内容、作业号和远端日志。旧卡上成功取回的 8 份作业按各自原 UUID 验证。新接入只接受重新核验过的显卡，仍用 21592。所有任务在独立目录执行。勿在更换设备后直接重用这些编号、哈希或设备标识。

[resume.py](resume.py) 在进程内恢复共享队列和运行入口的身份绑定，退出作用域即恢复旧配置。转移的通信回执分别为 [line02](../../../outputs/pa_opsd/grounded42_20261220_r1/line02/verified.json) 和 [line72](../../../outputs/pa_opsd/grounded42_20261220_r1/line72/verified.json)。两次均用实际隐藏的 SSH/SCP 往返检查，后者还绑定了两种新增前向的代码和输入。以下记录本轮命令的顺序和条件。每个 start 返回本机隐藏监控进程，等日志和对应的 verified.json 完整后再进入下一步，不平行发包。

```powershell
$m='scripts.experiments.grounded42'
$r='outputs/pa_opsd/grounded42_20261220_r1'
python -B -m "$m.resume" check
python -B -m "$m.resume" start check line02
python -B -m "$m.resume" start two_check line72
python -B -m "$m.resume" start runs line02 focus_smoke02
# 4 份共同条件逐位置一致后，再发 128 人
python -B -m "$m.resume" start runs line02 focus_fit02
python -B -m "$m.resume" focus probe_fit01 focus_fit02 check01 focuscheck01
python -B -m "$m.teaching_case" focuscheck01 case01
python -B -m "$m.head_weight" weight03 probe_fit01 focus_fit02
```

[head_weight.py](head_weight.py) 使用与训练包逐字节相同的前向 KL 计算。先用非对称小张量检查教师无梯度、开头 8 个词元乘三、按权重求平均、每批除以 4。再用 128 份真实自写稿对齐受监督的位置。按每一行实测的在线系数计算，只有冻结学生分布和前文时，直接 logit 梯度差才能由两组教师概率差推出。此项仅做事后解释，不能改变筛选门槛。初次仅取七组时执行 `python -B -m "$m.head_weight" weight02 probe_fit01`。[第 34 人的计算过程](../../../outputs/pa_opsd/grounded42_20261220_r1/weight02/开头加权.md)给出 56 段的覆盖位置。

评分时运行 `python -B -m "$m.grade_return" start localcheck localcheck02 blind02 clean cleance` 这类本地检查。[grade_return.py](grade_return.py) 先重算已封存的盲读标签，按作业的实际设备校验权重、训练日志和生成，再调用现有 judge.stage。原有的题目、模型、评分提示、解析、预算和账本均复用。用 dry 先确认组别和剩余额度，score 需匹配相同文件和预算记录的 dry。localcheck 和 dry 均不能增加请求数。[真实归档检查](../../../outputs/pa_opsd/grounded42_20261220_r1/localcheck02/device_receipt.json)及[离线回归](../../../outputs/pa_opsd/grounded42_20261220_r1/tests22/pytest.txt)包含同一端口的不同设备、盲读后核验、评分前账本变化、缺少干跑以及输入替换。

### 继续读同一份稿子和额外的一个词元对照

两版提醒均未满足条件，以下三组训练不含经验。修订稿真实采样出现无据片段的位置可由 [process_read.py](process_read.py) 重算。第二版与普通提醒的前八个词元由 [process_opening.py](process_opening.py) 配对。两份稿子的措辞原本就不同，该项只用于解释。随后复用原三种提示，另做只有一个词元不同的配对核查，先锁定 [比较约定](../../../outputs/pa_opsd/grounded42_20261220_r1/可以和当时的比较约定.md)和 [85 道旧题的可行步骤](prior_steps.tsv)。不影响先前筛选，不训练，不调裁判。

```powershell
python -B -m "$m.process_read" focuscheck01 weight03 case01 processread02
python -B -m "$m.process_opening" focuscheck01 early01
python -B -m "$m.modal" stage canprep01
python -B -m "$m.modal_batch" dry canpack01
python -B -m "$m.modal_batch" start check line73
```

[modal_batch.py](modal_batch.py) 只绑定此次对照的 probe_smoke03、probe_fit03，沿用已有三种教师提示、模型及正式验证程序。两次归档内都核查前四份的 12 对全词表向量相同。更早的 probe_fit01 覆盖七种提示，读取两批结果时按各自的输入核对。正式运行先等 recall 和 depth 完成。

## 数学备课续训、相同前文和目标权重

[本轮方法](../../../outputs/pa_opsd/grounded42_20261220_r1/现在的方法.md) · [七组结果](../../../outputs/pa_opsd/grounded42_20261220_r1/数学组结果.md) · [逐人算一次损失](../../../outputs/pa_opsd/grounded42_20261220_r1/两条前文与权重.md)

[paired_ratings.py](paired_ratings.py)用已锁定匿名文本和编号核对 rereview03 与 blind02 里的同一批修订稿，保留初读和复读，数学组的原判读原样转入 blind03。正式 Content 通过 [grade_return.py](grade_return.py) 在实际回传设备与原程序上依次检查 dry04 和 score03 后写入。输入是 math_fit02 的 140 人开发首答、固定官方上游和可复用的完整评分。新增的 140 次实际请求含 1 次重试。全任务累计 691 次。不要为复算再调用评分。

以下为已完成批次的主要命令，运行时后缀使用新的目录。首条只使用已定稿的 280 份成对标签，后面两条只重读已回传训练记录，均不调用接口或使用 GPU。

```powershell
$m='scripts.experiments.grounded42'
python -B -X utf8 -m "$m.paired_ratings" rereadpairs01
python -B -X utf8 -m "$m.same_prefix" begin01
python -B -X utf8 -m "$m.fork_weights" allocation02
python -B -X utf8 -m "$m.compare" pair06 rawce clean cleance math
```

[same_prefix.py](same_prefix.py)沿 clean_fit01 的两次学生计算，核对 128 个完整公开前缀、两组分词、停止符和非零直接梯度。只有首个不同词出现之前的词属于共同前缀，预测该不同词的位置仍然接受同前文监督。不同长度回放不保证数值相同，begin01 仅做记录。[fork_weights.py](fork_weights.py)只使用 probe_fit01 的同一路已采样词概率，沿原归约给首次分歧的目标权重建立上下界。前 4 人可用的 12 个全词表锚点另行双精度复算。保留失败的 allocation01、旧代码和修复后的 allocation02。测试见 tests/test_grounded42_prefix.py 和 tests/test_grounded42_weights.py。等权复算没有更新模型，不能替代重训。

[relative_weight.py](relative_weight.py) 同时核对 4 组联合训练实际分母、第一处不同的位置和称呼。运行 `python -B -X utf8 -m "$m.relative_weight" denominator01` 的归档见 [denominator01](../../../outputs/pa_opsd/grounded42_20261220_r1/denominator01/verified.json)。首个位置的在线总系数要再按教师词表分布拆分。只用这个系数不能判定比示范更支持哪一个词。旧示范和修订稿都复用，未额外生成或评分。

## 两份问句在不同前文上的教师回放

用 [last_question.py](last_question.py) 将 [128 行核对](last_question.tsv)与修订稿联合训练的原始采样对应，只读取已经存在的 [probe_fit01](../../../outputs/pa_opsd/grounded42_20261220_r1/probe_fit01/verified.json)。先重放 same_prefix 的监督核对，按分词字节位置核对问号句和等长末段，按题号配对重抽。文字边界另由逐前缀和逐后缀解码复算，逐位取原始概率，并独立按题求和重抽。保留 128 人、57 道题和每个缺失原因。没有新推理、训练或评分。

```powershell
$m='scripts.experiments.grounded42'
$r='outputs/pa_opsd/grounded42_20261220_r1'
python -B -X utf8 -m "$m.last_question" lastread01
$env:PYTHONPATH=(Get-Location).Path
python -B -X utf8 "$r/lastread01/independent.py" lastcheck01
python -B -X utf8 -m "$m.question_report" lastread01 lastcheck01
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_grounded42_last_question.py tests/test_grounded42_prefix.py
```

以上为历史命令。复核时将第一、三条的运行编号换为新目录，另存第二条程序并同步更换它内部的两个归档编号。已有文件不会被覆盖。读数见[两份问句](../../../outputs/pa_opsd/grounded42_20261220_r1/lastread01/两份问句.md)。同一份在线前文上，只读到自写稿实际词元的概率无法给其他候选词排序。

## 在真实训练前文上查一个数学词

[math_word.py](math_word.py) 使用固定 128 人中核准的 [math_word.tsv](math_word.tsv)，只读修订稿联合训练原始采样及七种备课中的 clean、math、state。未把这些位置作为训练数据。[原方案](../../../outputs/pa_opsd/grounded42_20261220_r1/自写数学词元核查约定.md)与[结果](../../../outputs/pa_opsd/grounded42_20261220_r1/wordread01/教师选的字.md)。保留最初只选位置的 wordprep01。更新概率差下界后，wordprep02 验证两次选择相同，wordread01 才读取相应概率。

```powershell
$m='scripts.experiments.grounded42'
$r='outputs/pa_opsd/grounded42_20261220_r1'
python -B -X utf8 -m "$m.math_word" stage
python -B -X utf8 -m "$m.math_word" wordread01
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_grounded42_math_word.py tests/test_grounded42_last_question.py tests/test_grounded42_prefix.py
$env:PYTHONPATH=(Get-Location).Path
python -B -X utf8 "$r/wordprep02/independent.py"
python -B -X utf8 -m "$m.math_word_report" wordread01 wordcheck01
```

上面是历史命令。现在重算直接用已有 wordprep02 清单，省去 stage，指定未使用的 wordread 编号。第二种核验另存独立程序并同步更新 wordread 和 wordcheck 编号。源代码、数据与题库逐一比对摘要，单个字以任一其他单一词元为对手，不能代替监测整句或证明实际部署效果。

## 21592 第三次接入与两组续训

北京时间 2026-12-21。旧卡上 state_smoke02 未拿到锁。检查进程、队列、共享目录和提交包后，保存 [中断证据](../../../outputs/pa_opsd/grounded42_20261220_r1/offline02/unreturned.json)。入口 [recover.py](recover.py) 只切换第三次接入的设备和核验记录，保留原 run、line、probe、verify 与已回传任务的哈希和原卡归属。下列编号用于追踪这次运行。已存在的编号不得当新目录重用。首三项网络预检仅回显小文件，真实短批 4 人各做一步，续训每组固定 128 人、32 步，部署首答另为 140 人。

```powershell
$m='scripts.experiments.grounded42'
python -B -X utf8 -m "$m.recover" local
python -B -X utf8 -m "$m.recover" start check line03
python -B -X utf8 -m "$m.recover" start two_check line74
python -B -X utf8 -m "$m.recover" start can_check line75
python -B -X utf8 -m "$m.recover" start runs line03 state_smoke03 state_fit03 trim_smoke03 trim_fit03
```

### 检查标出的旧稿原话

[trim_trace.py](trim_trace.py) 读取 [旧标记](../../../outputs/pa_opsd/grounded42_20261220_r1/trace01/positions.jsonl) 和旧稿、截短稿、修订稿。使用原分词与字符偏移两种方法核对 17 段的词元范围。先按示范长度加结束符计算每人的覆盖比例，再按人等权。示范交叉熵本身占一半，批量为 4，每个词元的系数为 0.5 / (4 × 该人示范词元数，含停止符)。先运行 `python -B -X utf8 -m "$m.trim_trace" stage` 存档 [cutcheck01](../../../outputs/pa_opsd/grounded42_20261220_r1/cutcheck01/verified.json)，仅建一次。等截短训练完成后，用 `python -B -X utf8 -m "$m.trim_trace" cuttrace01` 核对三个真实回传包的黄金词元、全一掩码、因果位置和直接梯度，按学生保存记录。无训练、推理和 API。

### 在同一个位置对照两个数学词

[预先固定的比较口径](../../../outputs/pa_opsd/grounded42_20261220_r1/同一前文的正误候选.md)仅覆盖 128 人训练批、57 题。沿用 wordprep02，93 人只替换一个已注册的词元，余下 35 人用同一稿复算两遍。每人分别用三种备课，在完全相同的自写前文上比较两个候选词。使用原 probe_gpu.py 全词表，复用 two_batch 和 modal_batch 的等前文与回传检查。4 人和 128 人都是零更新。离线核验必须保持此前已返回的训练包和三版提示不变。

```powershell
python -B -X utf8 -c "from scripts.experiments.grounded42.word_pair import prepare; print(prepare(True)['paired'])"
python -B -X utf8 -m "$m.word_batch" dry wordpack01
python -B -X utf8 -m "$m.word_batch" start check line76
# 先完成 recall、relation、depth 和可以/当时的 probe_fit03，检查前一阶段退出码
python -B -X utf8 -m "$m.word_batch" start runs line76 probe_smoke04 probe_fit04
python -B -X utf8 -m "$m.word_result" wordpairread01
```

按词表原概率统计正确、错误和其余，保留相同概率。题目自举按 20,000 次、种子 42，分开比较需看后文的条目。脚本保留同词在历史设备与新设备的差，不把不同设备的结果拼成候选对。回归用 `python -B -X utf8 -m pytest -q -p no:cacheprovider` 后跟 tests 下所有 test_grounded42 开头的文件。

### 本轮已停止

用户于 2026 年 12 月 21 日 11:54 指定跑完正在执行的一波后停止。state_fit03 和 trim_fit03 全部回传。已执行 `python -B -X utf8 -m "$m.paired_settings" pairscheck01` 和 `python -B -X utf8 -m "$m.trim_trace" cuttrace01` 复核实际训练包。上述 word_batch 只执行到网络预检，未启动 GPU 计算。recall、relation、depth、可以/当时、数学正误两候选以及额外评审和评分均不自动续跑。闲置核对只验证实际提交并回传的任务，运行 recover start idle check idle01 后由 stop_notice 再核对显卡、队列与归档并提醒。没有关机或释放操作。[本轮总结](../../../outputs/pa_opsd/grounded42_20261220_r1/本轮总结.md)。
