# 同一份学生草稿上的错误反馈

本分支只研究 LongTutor 首次教学正文的历史事实。学生导师是 Qwen2.5-7B-Instruct 加 420 人 SFT。冻结同一个 SFT 快照作教师。学生解题记录只有题目和作答结果，看不到学生如何算。本实验所说的“草稿”均为导师生成的教学稿。

[前向独立复核](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/probe_audit01/复核.md) · [旧 DK 的 74 份意见判读](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/review_audit02/判读.md) · [逐稿查证](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/review_audit02/逐稿审查.html) · [原始输出](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/)

## 数据及来源

- [固定清单](../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json)的 fit 顺序不变。128 人、57 道当前题，均属于 420 人训练池。开发 140 人、92 道当前题。按学生和当前题号均不相交。未排除他人历史中出现过当前题。封存集未使用。
- 复用 [DK 联合组](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/joint01/payload/)的公开提示、原参考正文、教师备课、样本顺序及归档代码。模型基座 a09a35458c702b33eeacc393d103063234e8bc28，九个文件逐一验 SHA-256。教师权重 8dee48a3，训练默认学生同起点。可选 joint42 学生 d4af9ecd，教师仍然固定，启动时另外核验学生张量，与本轮 420 SFT 结果单列。
- 教师备课已有数学切入点、过滤示范及可回顾的成功题号。本实验研究在实际错误处重申这些信息是否有帮助。没有调用新的外部模型。每条可引用记录按原始文本核验同一学生、题号、精确时间和结果，显式排除当前题号和同刻记录。原历史中训练 61 人、开发 72 人有同刻记录。未重算上游统计及预测诊断。图像只有占位符。
- 配对前向只向远端发送训练数据。开发清单在本机核对同一公开输入，无开发正文评分。训练时另发送仅含 ID、公开消息和预测诊断的开发数据。部署不加私有消息或二稿。

## 两种前向

|入口|给教师打分的原稿|额外条件|
|---|---|---|
|probe|联合续训途中每一批当时的学生采样，原始 128 条 token。各样本所处学生权重随当时批次变化|旧 DK 意见针对另一稿。用于检查意见迁到新稿后的作用|
|matched|训练前 420 SFT 生成的贪心初稿 128 条。直接复制 draft01/result/draft.jsonl，逐项核验公开提示、词元和原 DK 请求|7B 另读原 DK 的完整审稿提示写同稿意见。原 DK 复用 74 条旧意见，未新增调用。其余保留在全组|

主比较均固定教师和同一份学生首答前缀。只有反馈的来源或触发改变。

|内部名|实际做法|
|---|---|
|baseline|原教师，不追加提示|
|generic|出现指定风险时只提醒核对记录，不列具体题号|
|live|出现指定风险时重复公开卡中至少答对过一次的编号，并允许没有合适旧题时直接讲本题|
|always|有成功旧题就加与 live 完全相同的提示。127 人有成功旧题|
|self|同一冻结 7B 仅看从卡片抽取的编号、正误表和待查号，在 A 卡外、B 只有错误、C 至少一次正确、D 无待查号四种单词元里选一。再使用相同的历史语境、肯定措辞和成功题号限制|
|checked|7B 查号与规则一致而且符合触发条件时追加列表|
|dk_old|原 DK 开放式意见，使用原先的同题旧稿备课模板。对 probe 审的是另一稿，对 matched 审的是同一稿|
|self_open|仅 matched，冻结 7B 对同一初稿和原审稿消息贪心生成一条意见。批 12，上限 192 个新词元。两方按相同的原稿引文和停止条件决定是否采用|
|dk_redacted、self_redacted|仅 matched，隐掉引用字段，仍保留建议中的原句、题号或答案。只检查直接引用的影响|

旧 DK 审稿任务要求找最早一个实质问题，可能先指出数学错误。没有批评某个题号，不能据此说模型认定该题号正确。旧 DK 和 7B 的分词、生成上限与模型不同。7B 四类查号与开放写意见是两项任务。原审稿 74 条仅通过引文规则，尚不保证建议正确。开放审核与采纳入口均保留原文，不修复生成。

## 确定风险、可测位置与泄漏边界

1. 按原始学生采样 ID 的累积解码定位首个非当前题号的方括号数字。只在有成功旧题且出现历史语境时触发。触发条件为卡外题号，或该题在卡中只有错误且紧邻肯定措辞。正确记录与错误记录并存时，允许说“曾做对”。错题可以中性回顾。关键词只能筛查风险。卡外可能是检索遗漏。没有方括号时也可能编造经历。
2. 在与所有卡中成功题号分开的首个实际词元处，累加仍通向任一成功编号的下一词概率。包括数字过短或过长时的闭括号。若实际分词无法精确对齐就不造目标，保留该人并另列可定位数。已有成功编号的对照从第一位数字看起。
3. 完整编号概率以实际回复到左方括号为条件，沿每个成功题号和闭括号分别计算概率后求和。此处正确分支后缀是反事实续写，不是学生实际经历的梯度。没有给定引用前文的自由生成仍需单独验证。
4. 列表文案是已有卡片的函数，不传原稿、错误编号、错因或后文。live、self、checked 是否触发仍取决于写完的稿子，因此是后验训练特权，不能宣称为在线可见的因果决策。always 与草稿无关。开放审稿能看到全文，意见还可能包含引文和答案。固定学生逐词前文控制不了这类后验信息。
5. 全组 128 人保留无意见、无题号、无可测位置等情况。风险稿和已正确引用的子组分开报告。按当前题号在相同人员间成对重抽 20,000 次，种子 42，区间不包含训练和审阅波动。规则和自审的触发组合不构成严格单一模型能力比较。

## 训练

使用已存的 [DK 联合循环](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/joint01/payload/learn.py)及 [B0 训练钩子](../tutor_loss20/learn.py)。online.py 包装原采样调用，保留原输入和输出，在采样结束之后按本批四人的顺序追加教师消息。每批写 guards.jsonl，核对 CPU 和 CUDA 的 Torch 随机状态、NumPy 和 Python 随机状态、模块训练模式、活动适配器、可训练参数与梯度是否存在。规则和始终提示不调用审核模型。需要 7B 查号时，独立审核过程恢复进入前的模式和随机状态。CPU 测试专门模拟切换到 eval 并消耗随机数。

- 原参考正文含 EOS 逐词 CE 占 0.5。公开学生即时采样每条至多 192 个词元，温度 0.8，top-p 0.95。另一半为同一采样前缀上冻结教师到学生的全词表正向 KL。前八词元权重 3，其余 1，按每人权重和归一，再按批平均。沿用原浮点权重，部分值为 0.5000000298023224，验收绝对容差 3×10⁻⁸，损失用真实值复算。
- 两项都由提示最后一个位置预测首词，两侧只读学生在该位置以前已采到的 token。因长度停止的样本不补 EOS。诊断、检索和动作没有独立 CE 或 KL，正文错误也不额外打分。梯度只到学生 LoRA。
- AdamW 5×10⁻⁵，权重衰减 0，梯度裁剪 1，不跨批累积。种子 42 加本批起始下标。开启确定性算法及 CUBLAS_WORKSPACE_CONFIG。短批 4 人一步，只作技术验收。正式探索从同一起点重新开始，128 人各一次、32 步，开发 140 人、贪心批 12、上限 192。
- 核对每步 CE 与 KL 分项参数梯度、首批直接梯度、冻结教师张量和 logits、学生真实优化步、196 层有效更新及保存重载。正式首批须与本组短批相同。不同组更新后允许学生采样自然分叉。
- 开发固定预测诊断，按原 ID 保留所有人，离线核对四类混淆矩阵与 Macro-F1。局部引证线索和长度上限不代表教学质量。Content 若另行评测，由主会话统一使用固定 LongTutor 上游和同版裁判，避免重复计费。

## 复跑与状态

在 D:/OPSD 运行。prepare 只在本机备包。每次均使用新的阶段名，短批验收后才能备完整包。前向的完整结果须同时满足至少 12 处可定位、允许方向平均提高、升多于降、完整成功编号平均不下降，才能备训练包。门槛只用 probe，matched 仅作补充。同一任务的 GPU 排队和回传由主会话调度，模块不连接 SSH，也没有关机和 API 代码。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare probe_smoke02 probe smoke
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify probe_smoke02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare probe02 probe full
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify probe02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare matched_smoke02 matched smoke
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify matched_smoke02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare matched02 matched full
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify matched02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare live_smoke02 fit smoke
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify live_smoke02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare live02 fit full
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify live02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare always_smoke02 fit smoke --arm always
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify always_smoke02
python -B -X utf8 -m scripts.experiments.tutor_feedback20 prepare always02 fit full --arm always
python -B -X utf8 -m scripts.experiments.tutor_feedback20 verify always02
~~~

每条 prepare 与 verify 之间需由统一调度把该阶段的 payload 发送至北邮，工作目录为包根目录。使用已有无窗口 SSH/SCP 和设备互斥锁，执行同一 GPU 入口并带回 result、日志、退出码和逐文件 SHA-256 回执 returned.json。匹配实验的执行类型仍为零更新 probe，bind.study 和 verified.stage 记为 matched。

~~~bash
ROOT="$HOME/opsd-bupt"
PY="$ROOT/venv-official-opsd-cu128-20261209/bin/python"
MODEL="$ROOT/models/qwen2.5-7b-instruct-a09a354"
PARENT="$ROOT/runs/matched420_bupt_20261215_r1/sft420/adapter"
env AUTO_POWEROFF=0 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 "$PY" -B -u gpu.py "$MODEL" "$PARENT"
~~~

以下命令仅本地复核。recheck 独立读取回传对数概率和历史真实词元，不再跑模型。事后人工定位的风险清单仅用于复核这两份历史前向，不作为触发规则的训练输入。offline 核验同一份归档意见和逐条人工判读。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_feedback20.recheck probe_audit02 probe01
python -B -X utf8 -m scripts.experiments.tutor_feedback20.recheck matched_audit01 matched01
python -B -X utf8 -m scripts.experiments.tutor_feedback20.offline review_audit03
python -B -X utf8 -m pytest -p no:cacheprovider tests/test_tutor_feedback20.py -q
~~~

截至首次交接，probe_smoke01、probe01 和 probe_audit01 已核验，review_audit02 为本机人工意见复核。review_audit01 因只识别顿号连接的两枚题号中止，原记录保留。matched_smoke01、live_smoke01、always_smoke01 已备包，实际状态以各阶段的 verified.json 为准。对照训练只有在完成回传和审核后才可引用。任何前向和人工意见都不自动继承为新模型或经验。
