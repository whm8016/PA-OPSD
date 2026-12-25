# LongTutor 训练参考稿的本地数学核查

仅在 D:/OPSD 项目根使用 Python、tokenizers 和 Node。工作区[本轮输出](../../../outputs/pa_opsd/tutor_target20_20261220_r1/)另建，任何阶段都不覆盖旧目录。已完成判据固定、匿名判读、来源复算、逐人页面和本机验收。仅训练目标，不加载模型、评测回复、正式评分或封存数据。

## 直接查阅

- [结果和解释](../../../outputs/pa_opsd/tutor_target20_20261220_r1/实际CE正文核查.md)
- [逐人核对页](../../../outputs/pa_opsd/tutor_target20_20261220_r1/audit01/训练参考稿逐人核对.html)
- [本轮判据](判据.md)与[匿名原判](../../../outputs/pa_opsd/tutor_target20_20261220_r1/labels01/review.tsv)
- [分层计数](../../../outputs/pa_opsd/tutor_target20_20261220_r1/audit01/counts.csv)、[分题计数](../../../outputs/pa_opsd/tutor_target20_20261220_r1/audit01/by_question.csv)、[原文与配对](../../../outputs/pa_opsd/tutor_target20_20261220_r1/audit01/paired.jsonl)、[补充风险原句](../../../outputs/pa_opsd/tutor_target20_20261220_r1/audit01/supplement.jsonl)

## 复算已锁定判断

将 verify 后的第一个参数改为尚未使用的小写目录名。其余阶段指向原始留痕。仅显示匿名材料可运行 show。无需 GPU、网络、SSH 或模型权重。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_target20 verify replay_new deck01 labels01 audit01
python -B -X utf8 -m scripts.experiments.tutor_target20.check_report
python -B -X utf8 -m scripts.experiments.tutor_target20 show deck01 96 100
node scripts/experiments/tutor_target20/check_page.js outputs/pa_opsd/tutor_target20_20261220_r1/audit01
```

## 已执行流程

以下为历史命令顺序。seal01 和 witness01 是本轮固定依赖。不要在同一输出目录重复创建这些阶段。判读人先看独立题面，从第 1 条读到第 155 条，尚未打开分组映射时填写 blind01.tsv。首行为井号、空格及匿名卡文件 SHA-256，其后逐行写匿名序号、两维编码、连续原文短引、理由，使用制表符分隔。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_target20 seal seal01
python -B -X utf8 -m scripts.experiments.tutor_target20 deck deck01
python -B -X utf8 -m scripts.experiments.tutor_target20 witness witness01 deck01
python -B -X utf8 -m scripts.experiments.tutor_target20 show deck01 1 11
python -B -X utf8 -m scripts.experiments.tutor_target20 lock labels01 deck01 blind01.tsv
python -B -X utf8 -m scripts.experiments.tutor_target20 audit audit01 deck01 labels01
python -B -X utf8 -m scripts.experiments.tutor_target20 verify verify01 deck01 labels01 audit01
python -B -X utf8 -m scripts.experiments.tutor_target20.check_report report01
```

## 实现和边界

- [入口](__main__.py)固定签名与归档。[targets.py](targets.py)从 dk_teacher128_20261220_r1 的 continue01 和 demo01 读取实际纯 CE 序列，再比对 dk_joint42_128_20261220_r1 的 a02 和 b02。前者取 tokens，后者取 gold。重新分词并逐条检查人号、输入、结束符、长度、保留掩码及真实日志。联合训练的 tokens 是另一项监督的在线稿，不能送入参考稿评判。
- [witness.py](witness.py)只基于 37 个无图题号独立验算。按题号及完整原文去重并隐藏来源。无图两侧 164 个位置对应 155 份唯一稿。含图 46 人不做数学与代答判定。匿名原判由 [review.py](review.py) 绑定顺序、题、摘录和判据哈希。
- [compare.py](compare.py)恢复 128 全体、115 替换、13 回退及分题配对。输出中的 j 是匿名序号，i 为训练序号，均从 1 开始。old 表示 Continue / A，new 表示 Demo / B。前者和后者的同一正文在纯 CE 与联合训练中的梯度数值不要求相同。
- [cases.py](cases.py)在锁定后补查原定不覆盖的旧题类比、提示边界和实际监督位置，不改匿名判断。词元位置按正文从 1 开始，两端均含，不含提示。字符位置从 0 开始，右端不含。实际梯度均为输出层词元位置的范数，不是参数更新归因。
- [view.py](view.py)导出自包含页面。[validate.py](validate.py)做独立复算，有 11 种错误输入检验，使用 [check_page.js](check_page.js)校验筛选、定位及空结果。单个 AI 初审的固定标签不证明学生学会、引用真实或评测收益。
- [check_report.py](check_report.py)核对锁定六阶段、报告与入口链接、六张结果表、八处原文定位和部分数学边界。通过 matched420 的原有审计清单仅比对训练人号与题号，检查四个归档入口的训练配置、真实更新和实际使用的 KL 代码。无参数复查不写文件，附新目录名可保存配置、记录、代码和回执。
