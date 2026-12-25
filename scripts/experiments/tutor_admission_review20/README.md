# E2 旧题断言盲核

[预定口径](PLAN.md) · [复核规则的事前回执](../../../outputs/pa_opsd/tutor_admission_review20_20261220_r1/spec01/frozen.json) · [旧稿和构造测试](../../../outputs/pa_opsd/tutor_admission_review20_20261220_r1/pilot02/verified.json) · [全流程构造测试](../../../outputs/pa_opsd/tutor_admission_review20_20261220_r1/test01/verified.json)

只做本机核验。复用 E2 的训练材料恢复、原始词元校验、引证识别和按题配对统计。没有模型加载、API 调用、GPU 或远端入口。所有新产物都进入 outputs/pa_opsd/tutor_admission_review20_20261220_r1 下独立目录。程序不改 E2 的任何文件。

## 回传前

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_admission_review20 pilot pilot02
python -B -X utf8 -m scripts.experiments.tutor_admission_review20.dryrun test01
~~~

已在本地执行。复跑改用新目录名。spec01 先于两项测试锁定方案和输入摘要。pilot 读取原经验来源的 128 人初稿，按人复制测试去重和原文索引，核对 7 条已锁引文。旧稿中仅使用已有案例核验偏移位置。另有 16 个明确标为构造的边界句，用于找问号、跨句、转折、改用其他括号、并列题号、当前题与泛指经历造成的误报和漏报。pilot01 初次通过后，盲判回放增加比较器代码摘要检查，pilot02 用最终版本重新通过。

dryrun 使用单独的 SYNTHETIC_ONLY 文件夹，以构造编号、简化卡和固定测试字符串验证署名隐藏、位置核验、改动后拒绝、合并、分母和题干簇重抽。没有读取 E2 回传。测试数字都不能当作模型效果。

## 正式回传后

只在 E2 正式任务通过原验收后执行以下步骤。首次用新目录，后续回放不重做发牌。下列命令是入口说明。正式结果到达前均未执行。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_admission_review20 deal deck01 admit01
python -B -X utf8 -m scripts.experiments.tutor_admission_review20 show deck01 1
python -B -X utf8 -m scripts.experiments.tutor_admission_review20 lock deck01 marks01
python -B -X utf8 -m scripts.experiments.tutor_admission_review20 replay deck01 marks01
python -B -X utf8 -m scripts.experiments.tutor_admission_review20 score deck01 marks01 score01
~~~

deal 检查通过验收的整批 147 人及 441 个公开输入、原始回复、完整词元和 16 名空卡人员的重复性。只读 E2 的回传回执、任务材料和原始首答，不读已生成的判分。按人和全文去重，以随机密钥排序。show 的最后一个数字是批号，最多 12 篇为一批。只读 blind.jsonl 与 cards.jsonl。show 会缩短题干显示，判断时以原卡完整题干和时间为准。原话不够定位时按同一人的 prior 核查卡外记录，不能拿相邻人的记录当证据。private 文件只在锁后解读。

### 盲判录入

新建 marks01 目录。每批按盲卡顺序在 b01.tsv、b02.tsv 等文件录入，每行六个字段，用制表符分隔。同一文章可写多行，逐个题号、逐个独立断言记录。

|字段|用法|
|---|---|
|key|三位字符串，前导零保留|
|loc|show 中显示的候选编号位置，从 1 开始。没有文字编号写 `-`，自动列表未收录但确有数字编号写 `+`|
|kind|主标记一个，后接可选标记。不重复|
|qid|实际文字编号，或无编号时可唯一对应的旧号。本题可写 `@`，无从指定写 `?` 并标 L。不涉及旧事写 `-`|
|quote|连续逐字原话，含对应的编号。跨行用 `\n`。空稿用 ∅|
|why|写清对应旧题、确切依据或无法判断的原因|

|主标记|含义|
|---|---|
|T|肯定当时做对或准确完成唯一所求|
|P|表扬或说某一步做得好、已掌握，未必说全题正确|
|F|回顾时说曾答错|
|M|中性回顾，包括单纯提及或描述当时做法|
|H|真疑问、条件、未来或假设，未肯定当时成功|
|Z|没有过往主张、只讲本题、数字只是运算或列举|

|补充标记|含义|
|---|---|
|S、U|具体旧题条件或方法，确有可迁移教学联系。U 还须有 S、能定位卡内证据、没有 L 或 Q|
|Q、L|旧题条件或数学关系确切错误，指代或证据不足|
|G、A|无学生步骤依据的个人断言，没有稳定能力证据却推断已掌握|
|C、Y|把过去错因说成事实，保留“可能”等猜测。C 须有 G|
|X、J|把题中角色行为说成学生亲自做过，当前题曾答对与相似题指代有歧义。X 须有 G，J 须对应本题|

例如旧题错、思路被表扬时，同一 loc 可分别记 F 和 PG。引用两个旧号的并列句要分两行。不能因没有方括号就自动填 Z。每一个候选号都要覆盖，纯数学括号写 Z。每篇都要有记录，另标无编号的历史断言。字面声称本题以前答对且所指确定时记 T 与 @，没有题号的表述也保留。泛称“以前那道题”无法找回时按实际语义加 L。明确说错和缺依据分别判断。未得到过程记录时，不能把题型支持某方法当成学生当时真用了它。

### 揭组与检查

lock 逐条核对原话、位置和完整性，生成 labels.jsonl 与 lock.json。replay 从原始卡和录入重新核对，score 要先通过 replay 才能解读来源映射。之后重新运行原 E2 固定规则，与个人判断比较。

- people.jsonl 保留每人每组编号、原话、判断、依据、规则逐处输出和三路配对变化。disagreements.jsonl 单列原规则范围内误报或漏报的位置。其他编号、无编号及本题断言保留在 people.jsonl，不能混作原规则范围内的漏报。
- detector.json 统计人和位置两个层面的混淆计数，另含同一旧题保留、变成非肯定、改说别题、仅泛称和不再提及。useful 是有明确教学关联的卡内回顾，safe 额外排除同一旧题上的错误、无据肯定或过程与能力断言。题号只是链接到证据的途径。
- summary.json 保留三组全分母、子组、差值和题干簇抽样区间。主方向为 lesson 减 generic。代码将每人每组按至少一次计数，多个断言之间允许交叉。数据只能用于核对引证习惯。教学整体质量与学生收益需要其他证据。
