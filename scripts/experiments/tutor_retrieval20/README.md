# 卡片不变，从 199 条历史中再找一两道题

[逐组结果、例子和审阅](../../../outputs/pa_opsd/tutor_retrieval20_20261220_r1/结果.md) · [冻结方案](../../../outputs/pa_opsd/tutor_retrieval20_20261220_r1/rank01/plan.json)

仅在本地 CPU 运行。固定训练池 128 人和开发 140 人。无模型训练、GPU 前向、裁判 API 或封存集。使用 LongTutor `ba40af3b9e976f5960c42a15a645c0e9c3a7d718` 的现有数据。衡量能否把参考正文中的历史题号补进证据卡。这里没有让导师重新生成，也不估计教学收益。

## 边界和方法

[R 路排序器](ranking.py) 只解码每行标识和前两条公开消息。训练数据的第三条回复、教师材料、记忆提问、诊断及其后的字段不进入排序。应用已有 [DK 联合输入](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/plan.json) 的原卡，每条逐一比对同人原始题号、题干、时刻与正误。第 118 名开发学生同一题号先错后对，两条都保留。原卡如何形成保持不变，不能将这里的严格时间限制推广到原有统计和诊断。

候选来自同一人 199 条记录。只取严格早于当前时刻的异题，排除所有已在原卡的题号。相同旧题号保留最近一次，时间完全相同时按原记录靠前者。每个候选仅含题号、公开题面、时间和原位置，正误只作事后核查。核对的是每人新增 1 条和新增 2 条的两个预算。原卡内容、顺序和条数都保留。

|方法|排序规则|
|---|---|
|recent|按时间从近到远，时间相同取原位置靠前者|
|tags|当前和历史知识点集合的交集大小除以并集大小。得分相同按时间和原位置|
|bm25|沿用旧检索器的题干处理，去掉数值、图像编号、选项和题型，按相邻两字符统计 BM25。每人只在符合时间限制且原卡未展示的去重候选中计算词频|
|alternating|按 BM25 第一名、知识点第一名、BM25 第二名、知识点第二名依次交替，遇到重复题号跳过|
|formula|使用 [已有静态题表](../../../outputs/pa_opsd/student_state_research/20261218_r1/handoff03/release/README.md)。先看同一数学关系，再看同一所求角色、同一条件。三个条件按顺序优先，所求和条件要求数学关系相同。只使用无图且有结构记录的题对。其余保持交替顺序|

三种文本和知识点排序若正分候选用完，按最近时间补满。公式不读取标准答案、作答过程或个人状态。表内题目由人工核查，只说明已整理的静态关系能否改变排序。知识点、BM25 和交替复用[原题干处理](../opd_evolver/conditional_memory.py)与[原打分公式](../opd_evolver/method_retrieval.py)。旧函数要求每条有合法作答结果，回归测试在全部 268 人上分别将旧函数的输入强制为全对、全错，两次分数和顺序均与本次无正误版本一致。

## 先冻结再查参考

从项目根目录执行，重跑更换所有输出阶段名。
```powershell
python -B -X utf8 -m scripts.experiments.tutor_retrieval20 freeze rank01
python -B -X utf8 -m scripts.experiments.tutor_retrieval20 score score01 rank01
python -B -X utf8 -m scripts.experiments.tutor_retrieval20 check check01 rank01 score01
python -B -X utf8 -m scripts.experiments.tutor_retrieval20.supplement supplemental01 rank01 score01
python -B -X utf8 -m unittest discover -s tests -p test_tutor_retrieval20.py -v
```

- `rank01` 先写代码快照、方案、输入签名、两组候选每题特征及五种全排序、汇总、冻结凭据。原始排名按人存为 fit.jsonl 和 dev.jsonl。
- `score01` 先重算核对全排序，再导入[核对程序](scoring.py)，读训练原参考和官方开发 GOLD。保留单独方括号内的数字并去掉当前题号，按人和历史题号去重。整组保留无题号、仅同刻及多处引用。原卡和新增命中按题号计，出现次数不重复计。与旧的只取单次出现题目口径分列。
- `check01` 独立重新排序、读取参考、逐行比对前一次记录和汇总。`supplemental01` 提供三名训练学生的摘录和按当前题号整簇重抽的配对差。固定检索结果，5,000 次，种子 42，按人等权。
- 每组结果都保留精确题号和另一旧题同簇的区别。近重复簇沿用[题面模板与字符重叠实现](../study_cards/math_state/history.py)在原静态表中的划分。它不构成数学等价或教学必要的标签。对同簇记录另外排除有图题、列出原历史只有答对或有过答错的情况。任何替代题均应按它自身的题号和事实引用。
