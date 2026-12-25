# Harness V4 固定起点的五组独立续训

[本轮结论与权重](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/README.md) · [六组逐人对照](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/readerFinal01/逐人对照.html) · [全部配对](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/tablesFinal01/结果表.md)

[运行目录](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/) · [教师材料与证据](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/materials03/审阅.md) · [训练入口审阅](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/trainAudit02/审阅.md) · [零更新探针](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/probeAudit03/README.md)

## 对照与数据

2026-12-24 预定主比较为 E 对 A、E 对 B、各组对未续训第一轮。C 对 B 单看数学提示，D 对 B 单看明确历史提示。E 同时增加数学、历史、教学要求，不能用 E 对 C 直接估计单一历史效应。D 的 14 名无选题者沿用 B 教师输入，仍保留在完整分母。这里只比较正文生成。

|组别|监督正文|教师额外可见内容|
|---|---|---|
|S 起点|已学过清洗版 420 人一轮|无续训|
|A 纯 SFT|全权重 CE|无教师|
|B 公开教师|一半 CE、一半正向 KL|与学生相同|
|C 数学|同 B|按同题核验的数学提示|
|D 历史|同 B|有据旧题的题意定位和引用边界|
|E EPI-OPSD|同 B|C、D 两类材料与教学引导要求|

Qwen2.5-7B-Instruct a09a354，首轮清洗 SFT420 适配器 8618589c。全部独立加载该起点，不继承任何短批或其他组更新。V4 完整卡，外置预测诊断与策略。固定 128 人属于已学过的 420 人，不能解释为新学生留出。57 道训练当前题。开发 140 人 92 道当前题，学生和当前题均不重叠。训练 CE 覆盖相同正文和 EOS 共 21,153 词元。训练前本地逐条核对 V4 输入、旧题记录、同刻标记、数学提示与证据位置。公开版仅包含基线数据和 B 教师，和组合版的共同字段逐词一致。

冻结教师，线上采样来自正在更新的学生。训练每人按对应有效位置取平均，四人取均值，正向 KL 按学生实际前缀预测下一词元，全词表、各位置等权。seed 42，AdamW 5e-5，32 步，LoRA r8、alpha 16，梯度范数裁剪为 1。CE 对公开输入下的示范做教师强制，KL 对学生自己生成的回复做同前缀对齐。无诊断金标 CE、动作蒸馏或开头加权。两组都能看到外置诊断结果，不将其变化归于本轮训练。

## 入口和回执

在 D:/OPSD 根目录执行。已有实验目录不得覆盖。代码、输入及脚本哈希以每个作业的 payload、config.json 和 input.tgz 为准。pin.py 核对当前设备、九份基座文件与适配器。连接、验证和监控使用下方同一静默方式，地址和端口须按实际实例重新核对。

```powershell
$env:PYTHONHASHSEED='0'
$root='outputs/pa_opsd/v4_opsd128_20261224_r1'
function Start-V4Stage([string]$Stage,[string]$Module,[string]$Options) {
    New-Item -ItemType Directory -Path "$root/$Stage" -ErrorAction Stop | Out-Null
    Start-Process -WindowStyle Hidden -FilePath (Get-Command pythonw.exe).Source -ArgumentList "-B -X utf8 scripts/experiments/harness_forward140/silent.py $root/$Stage scripts.experiments.$Module $Options"
}
# 典型调用，端口仅表示本轮实例
Start-V4Stage access01 raw_v4_420.access 'auto 21592 21647'
Start-V4Stage pin01 v4_opsd128.pin ''
Start-V4Stage public01 v4_opsd128.public ''
python -B -X utf8 -m scripts.experiments.v4_opsd128.materials "$root/materials03"
Start-V4Stage probeB01 v4_opsd128.dispatch '21592 B public'
Start-V4Stage probeE01 v4_opsd128.dispatch '21647 E materials03'
python -B -X utf8 scripts/experiments/v4_opsd128/probe.py --compare "$root/probeB01_gpu/result" "$root/probeE01_gpu/result" --fit "$root/materials03/fit.jsonl" --out "$root/probeComparison"
```

每个阶段须等待前置作业回传，按实际运行状态衔接。原 probeB01 的控制进程因应用更新退出，使用 reattach.py 在 recoverB01 核实输入包与远端退出状态后仅回传。access02 复核同一设备。materials01 初次读入 560 条训练和开发词元时错按 420 条校验，未生成训练包。materials02 完成初版，materials03 将 3 条选项信息不足的旧题改为只引用题意。使用后者。GPU 作业名称均加 _gpu，先锁物理卡，再运行，退出后打包结果和校验和。SSH/SCP 使用 CREATE_NO_WINDOW，远端 AUTO_POWEROFF=0。

```powershell
Start-V4Stage A_short01 v4_opsd128.lane '21592 A public01 short'
Start-V4Stage B_short01 v4_opsd128.lane '21647 B public01 short'
Start-V4Stage laneA01 v4_opsd128.queue 'A_short01 21592 A_full01,full,A,public01,A_short01_gpu'
Start-V4Stage laneE01 v4_opsd128.queue 'probeE01 21647 E_short01,short,E,materials03'
Start-V4Stage laneEB01 v4_opsd128.queue 'laneE01 21647 E_full01,full,E,materials03,E_short01_gpu B_full01,full,B,public01,B_short01_gpu'
Start-V4Stage laneCD01 v4_opsd128.queue 'laneA01 21592 C_short01,short,C,materials03 C_full01,full,C,materials03,C_short01_gpu D_short01,short,D,materials03 D_full01,full,D,materials03,D_short01_gpu'
Start-V4Stage grade01 v4_opsd128.score 'queue A_full01 E_full01 B_full01 C_full01 D_full01'
```

lane.py 调用 train.py 打包及验收，train_learn.py 为实际 GPU 损失和反传。每组短批 4 人、1 步、生成开发 4 人，检查冻结、真实更新、梯度、重载和本地诊断。正式训练复核第一步权重及轨迹一致性。首答都是无特权公开消息、单人贪心、上限 384，EOS、空答和截断逐例保留。开发评分仅在该组 140 份回传完成、训练验证及起点公开输入核对通过后发出。

Content 使用上游 ba40af3b9e976f5960c42a15a645c0e9c3a7d718 的官方单项函数，北邮 deepseek-v4-flash，温度 0，裁判上限 2500，四维等权均值，独立 overall 另列。只复用同请求，保留所有失败。全组共用 content01 账本，上限 735 次含 35 次重试。教学正确性 IC 另保留最多 180 次含补评，优先复用同提示同回复，只对事前选择的 S 和 E 作 140 人配对，避免全组重复付费。主比较按当前题号整簇重采样 20,000 次，种子 42，区间只反映此开发集的配对波动。历史及数学核验与官方四维分开。

## 离线复算和逐条核验

下列命令记录模块名、参数及依赖次序。上面的静默启动函数立即返回，每项依赖先核实前一目录的 exit.txt 和验收文件。重算请使用新目录名，后续输入同步指向新目录。已完成的评分、盲核和训练均可直接在本机复用。不得为复查重发整组请求。

1. blind 的 prepare 读取固定开发集和原始首答。按[初次核验约定](核验约定.md)逐人匿名审阅各分片。采样顺序保存在 mapping.jsonl，初次分片固定，分片内的顺序为随机。若要复核旧标签，直接读取原目录。重新生成分片后，不得沿用另一次的标签。
2. 首轮核验发现历史错误增多。追加[旧题正误复核](历史正误复核.md)，每轮 3 个分片，混合 3 组模型，分别审阅同一批 140 人，每位审阅者每轮只看每位学生的一份回复。两轮分配依次为 S、A、E 及 C、D、B。正误方向按第一处最高优先级陈述归类，程序验证引文与旧题位置。保留模型阅读可能造成的差异。
3. IC 使用固定单回复学科正确性量表。prep01 预先逐人检查题面、学情卡、原金标及预测全文。S/E 的 280 份请求中旧记录复用 134 份。call01 首次请求遇到限流。ic_resume 只改变发送间隔与并发，复用原有请求账本、解析器、失败状态和 180 次总上限。每次等上一进程退出，确认仍有未返回项才补缺。有效空分保留且不重发。report 按两侧共同有数值的人配对。

```powershell
# 以下是已归档步骤的调用示例。prepare 后需要独立审阅生成的分片，再执行 collect。
Start-V4Stage set_54 v4_opsd128.blind 'prepare E E_full01'
Start-V4Stage claims01 v4_opsd128.polarity 'prepare set_73 set_19 set_54'
Start-V4Stage claims02 v4_opsd128.polarity 'prepare set_28 set_46 set_91'
Start-V4Stage blindFinal01 v4_opsd128.blind 'collect set_73 set_19 set_91 set_28 set_46 set_54'
Start-V4Stage claimsFinal01 v4_opsd128.polarity 'collect claims01 claims02'
Start-V4Stage second01 v4_opsd128.polarity 'prepare set_73 set_19 set_54'
Start-V4Stage second02 v4_opsd128.polarity 'prepare set_28 set_46 set_91'
# 在第二次打乱的分片中独立审阅，不读取上一次的标签。
Start-V4Stage secondFinal01 v4_opsd128.polarity 'collect second01 second02'
Start-V4Stage agreementFinal01 v4_opsd128.reader_agreement 'claimsFinal01 secondFinal01'
Start-V4Stage ic01/prep01 v4_opsd128.ic 'prepare SE E_full01'
# call 和 ic_resume 使用真实网关。本机已有完整账本时只运行 report。
Start-V4Stage ic01/call01 v4_opsd128.ic 'call'
Start-V4Stage ic01/call02 v4_opsd128.ic_resume '4 3.5'
Start-V4Stage ic01/call03 v4_opsd128.ic_resume '3 6'
Start-V4Stage ic01/call04 v4_opsd128.ic_wait ''
Start-V4Stage ic01/call05 v4_opsd128.ic_wait ''
Start-V4Stage ic01/call06 v4_opsd128.ic_length ''
Start-V4Stage ic01/report01 v4_opsd128.ic 'report'
Start-V4Stage compareFinal01 v4_opsd128.analyze 'SABCDE'
Start-V4Stage qualityFinal01 v4_opsd128.quality 'compareFinal01 blindFinal01'
Start-V4Stage risksFinal01 v4_opsd128.risks 'qualityFinal01 claimsFinal01'
Start-V4Stage matchesFinal01 v4_opsd128.same_event 'compareFinal01 claimsFinal01'
Start-V4Stage wordingFinal01 v4_opsd128.wording 'compareFinal01'
Start-V4Stage tablesFinal01 v4_opsd128.tables 'compareFinal01 qualityFinal01'
Start-V4Stage readerFinal01 v4_opsd128.reader 'compareFinal01 blindFinal01 ic01/report01 claimsFinal01 secondFinal01'
Start-V4Stage readerCheckFinal01 v4_opsd128.reader_check 'readerFinal01'
```

analyze 从裁判返回重新解析分数，按人等权，按 92 道当前题整簇重采样。每组分母始终为 140。quality 核对首答哈希、原核验到新核验的变化和相同回复的判断分歧。risks 对正误说反做配对复核。same_event 只在同一人、同一历史位置、题面和时间都相同的情况下，比较两组是否说反，同时核对原始生成词元的第一处分歧。wording 计称呼、时间词、疑似题号和正误字样。reader 只内嵌已核实的本地数据，reader_check 在 390 与 1280 像素宽度逐条检查回复、分数、证据、过滤和翻页。复核分歧保留两份，不改第一轮结果。

IC 新增 167 次含失败，E 第 99 人在上限 12,288 时未返回有效结论。最后一次单独试 24,576 时遇到 HTTP 504，保留缺失，不再重发。报告使用共同有效的 133 人，并单列空值与极值范围。[用量与缺失](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/ic01/README.md)

## 示范复读与实际监督

原稿、清洗稿各分两次独立打乱，按同一规则逐人核对可见旧题和完整回复，每个版本的两份判断分别放在 1 和 2 子目录。比较阶段不改训练数据。snapshot 只在对应训练已经完成 32 步后读取不可变的结果文件。回传后再与完整归档逐一比对。

```powershell
Start-V4Stage traceAE01 v4_opsd128.snapshot 'AE'
Start-V4Stage traceCB01 v4_opsd128.snapshot 'CB'
Start-V4Stage traceD01 v4_opsd128.snapshot 'D'
Start-V4Stage demo01 v4_opsd128.demo_claims 'prepare'
Start-V4Stage sourceDemo01 v4_opsd128.demo_claims 'prepare original'
# 先回读核验每个分片 128 条独立标签和原文，之后 collect。
Start-V4Stage demoReview01 v4_opsd128.demo_claims 'collect demo01'
Start-V4Stage sourceReview01 v4_opsd128.demo_claims 'collect sourceDemo01'
Start-V4Stage demoPair01 v4_opsd128.demo_pair 'sourceReview01 demoReview01'
Start-V4Stage labelGrad01 v4_opsd128.label_gradients ''
```

[示范对照](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/demoPair01/README.md)检查同一批 128 人两稿的正误表达。[CE 读出](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/labelGrad01/原始位置与梯度.csv)按实际词元检查目标 ID、因果移位、权重和每个位置上输出层梯度的范数。该范数不能直接表示参数更新方向。

## 零更新前向与分词复核

早期 probe 和 natural 只留“对”和“错”两个单字的得分。Qwen 的“答错了”以“错了”单词元结尾，初版结果只用来对照旧值。正式解释以 family_replay 和 family_verify 为准。主比较是“对”的概率与“错”和“错了”的概率和，全词表归一，不以二者重新归一。另列加入“错误”的敏感性以及其他词的概率。给定前文与独立首答分开报告。

- [题干前文](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/probeAudit05/README.md)把给定编号的前文换成实际旧题题干，128 人、450 次历史、4 种视图，末位读出“对”和“错”。相同输入可去重，统计仍覆盖每条记录。此项独立于学生自然首答。
- [训练前缀回放](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/replayPrep01/README.md)只查 E 第一次独立生成时的同一位置。先在 trajectory01 打乱全部 128 条，按指定词第一次出现的位置做两次独立核验。79 人有目标词元，另 49 人只核对首词。前缀保留原词元，禁止解码后重分词取位置。prefix_evidence 在看到前向结果前固定题意是否先于对错出现，并核对备课指向的事件。教师间正向 KL 梯度差是同一学生输出位置上的条件比较，无法据此还原所有参数更新。

```powershell
Start-V4Stage trajectory01 v4_opsd128.replay_review 'prepare'
Start-V4Stage trajectoryAudit01 v4_opsd128.replay_review 'collect trajectory01'
Start-V4Stage prefixMap01 v4_opsd128.prefix_evidence 'prepare'
# 下两项 dispatch 在同一张已核验空卡上依次启动，不与训练并行争卡。
Start-V4Stage replay01 v4_opsd128.replay_prefix_dispatch '21647 replayPrep01'
Start-V4Stage replayAudit01 v4_opsd128.replay_prefix_verify 'replay01_gpu'
Start-V4Stage prefixReport01 v4_opsd128.prefix_evidence 'report prefixMap01 replayAudit01'
Start-V4Stage familyReplay01 v4_opsd128.family_replay ''
Start-V4Stage natural01 v4_opsd128.natural_probe_dispatch '21647 full'
Start-V4Stage naturalAudit01 v4_opsd128.natural_probe_verify 'natural01_gpu'
Start-V4Stage devRead01 v4_opsd128.dev_readout_dispatch '21647'
Start-V4Stage laneFamily01 v4_opsd128.family_lane 'devRead01 21647 family01'
Start-V4Stage devReadAudit01 v4_opsd128.dev_readout_verify 'devRead01_gpu'
Start-V4Stage familyAudit01 v4_opsd128.family_verify 'family01_gpu'
Start-V4Stage archiveFinal01 v4_opsd128.archive_check 'final'
```

laneFamily01 等待 devRead01 结束，按原始批次和原精度复核训练端 450 次旧题与开发端 522 次旧题。开发集第 21、116 人没有可引用历史，保留两人作为流程对照。family_verify 逐行比较原始 logits，复查载入权重、全词表分母、第一候选、同分及错向候选。archive_check 逐文件核对每个上传包、回传包和解压内容，另将训练早期取回的记录与最终文件比对。跨会话接续实验时，先检查实际排队情况，有任务接用的实例保留。零更新核验不产生新训练权重和裁判请求。

[更正后的题干复算](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/familyAudit01/README.md) · [原训练前缀复算](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/familyReplay01/README.md) · [原始生成词元与梯度](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/审阅.md)

## 训练结束后的独立复核

本轮 [trainAudit03](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/trainAudit03/verified.json) 在本地调用归档的 trainAudit02/audit.py，重新构建十份训练包，取回机上短批与正式训练的各项记录。随后 weight_check 对实际上传包的哈希逐一复核，从磁盘上的父权重和十份学生适配器直接计算低秩参数与有效权重的变化。公式及分组见[实际权重复核](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/weightCheck01/verified.json)。变更测试时保留所有失败目录。tests06 因新增用语列、测试仍按旧列检查而报错，tests07 更新了完整列及反例，tests08 增加低秩公式数值验证，tests09 在全量比较补齐 D 与 C 后通过 49 项测试。

```powershell
$env:PYTHONPATH=(Get-Location).Path
$env:V4_MATERIALS=(Resolve-Path "$root/materials03").Path
New-Item -ItemType Directory "$root/trainAudit03" -ErrorAction Stop | Out-Null
Start-Process -WindowStyle Hidden -FilePath (Get-Command python.exe).Source -ArgumentList "-B -X utf8 $root/trainAudit02/audit.py trainAudit03" -RedirectStandardOutput "$root/trainAudit03/run.log" -RedirectStandardError "$root/trainAudit03/errors.log" -Wait
Start-V4Stage weightCheck01 v4_opsd128.weight_check 'trainAudit03'
python -B -X utf8 -m unittest discover -s tests -p 'test_v4_opsd128_*.py' -v
```

## 全量交叉检查与报告

Content 五组返回各自的 140 份有效分数后，按上文顺序完成 compareFinal01 及各项复核。以下两步只读本地回执。重新核对时，请给输出目录取新名。

```powershell
Start-V4Stage release01 v4_opsd128.release_check 'compareFinal01 qualityFinal01 risksFinal01 tablesFinal01 readerFinal01 readerCheckFinal01'
Start-V4Stage routeData01 v4_opsd128.route_compose 'compareFinal01 qualityFinal01 risksFinal01 ic01/report01 demoPair01 matchesFinal01 familyReplay01 familyAudit01 agreementFinal01'
```

[release01](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/release01/verified.json) 比对 840 份原始回答、140 人的顺序、92 道当前题、每组逐题得分与均值、两轮错题定位、实际 LoRA、页面及请求账本。Content 705 次，IC 167 次。复算零新增调用。[routeData01](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/routeData01/pages.json) 只整理四页正文及表格，数据源哈希由 verified.json 记录。

报告只在原件独占可写且源文件哈希未变时更新一次。route_insert.py 的 check 模式先核对去掉插入片段后原文档各成员逐字节不变，apply 模式把同一片段写回原文件。render_route.ps1 隐藏启动独立 Word，只读导出更新前后页面。route_scan.py 比对正文文本和正文渲染像素，排除页眉页脚。已写入的原件不重复执行 apply。
