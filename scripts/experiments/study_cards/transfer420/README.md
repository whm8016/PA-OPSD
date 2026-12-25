# 420 条历史题匹配复核

[逐条对照](../../../../outputs/pa_opsd/transfer420_20261219_r1/build03/旧题匹配前后.html) · [数学关系表](../../../../outputs/pa_opsd/transfer420_20261219_r1/table01/数学关系表.csv) · [结论、样例和边界](../../../../outputs/pa_opsd/transfer420_20261219_r1/复核说明.md)

仅做离线数据复核。固定输入在 outputs/pa_opsd/gold_evidence_first/inputs_v1/sft_memory_first.jsonl。只从 messages[1] 读本人历史与当前问题。原表、题目元数据和旧首选在 outputs/pa_opsd/structure420_20261219_r1/release/teacher_only。原始图片从 data/xes3g5m/official/XES3G5M/metadata/images 取。上次教师试验的 plan02/cases.jsonl 仅用于核查旧首选，不参与新选择。未触碰封存集。

在仓库根目录运行。下列为已执行命令，复跑要替换 retrieve.py 中的 OUT 为新的独立目录并先创建该目录，或对已有 index01 使用未占用的输出名。检索用 scikit-learn，网页自测用 Playwright 和本机 Chrome。请保留 Python 断言。

~~~powershell
python -X utf8 -B -m scripts.experiments.study_cards.transfer420.retrieve index01
python -X utf8 -B -m scripts.experiments.study_cards.transfer420.build build03
python -X utf8 -B -m scripts.experiments.study_cards.transfer420.verify build03 audit02
python -X utf8 -B -m scripts.experiments.study_cards.transfer420.check_page build03 ui02
python -X utf8 -B -m scripts.experiments.study_cards.transfer420.export build03 table01
~~~

## 怎样复核

1. retrieve.py 核对输入 SHA-256、稳定键和截止时间。保存 420 条 prefix 和候选 hits。每题建立去数字文本、题簇、知识点、路径、字符 n-gram 倒排索引。只检索实际出现在本人历史中的记录。稀疏文本相似度达到 0.16 或进入个人前四且至少 0.06 可送复核。旧 591 对全部并入审核。文本分、题簇和原判均不参与采纳与排序。
2. patterns.psv 是按题标注的结构字典。每行依次为题号组、求解模板、表示式和推理。transfer.psv 是按模板写的有向规则。每行依次为旧模板、当前模板、关系层级、共享推理和变化。由 Codex 阅读题干、已有数学编码和相关图像后编写，未经第二位标注者盲审。部分表达式是归纳后的示意式。未自动解决开放题库的结构抽取。
3. build.py 将模板倒排结果与各自历史相交。compare 只读模板和有向规则。匹配须有明确的共同求解结构，未知模板保持未确认。资料冲突暂停。用作成功类比须历次全对。同构先于变式，再按最近正确时间排序，完全同时按题号升序打破平局。步骤、答错及对错并存另存。原题号相同与同刻记录排除，不排除同簇异题。
4. build03/teacher_only 下的 pairs.jsonl 为 931 对复核记录，evidence.jsonl 为 2122 个样本与旧题的交集及原始作答位置，train420.jsonl 为选题清单，items.jsonl 保存复核素材。old 是旧题，current 是本题，shared 是可迁移推理，delta 解释差别或拒绝原因。previous 是旧表首选，selected 为新首选或 null。eligible 为全部可推荐的成功旧题，steps 和 other_outcomes 仅供复核。文件不能直接用作学生输入或蒸馏目标。页面保留原图，个别原图中文字本身显示为方框。
5. verify.py 另写解析器重读全部输入，复算每个历史交集和排序，检查原表、禁用材料、无数字提示、各表一致性、旧试验对齐。合成模板只测试索引和方向性，不进入数据。check_page.py 遍历每行和展开项，检验窄屏和导航。export.py 单独导出全量同构与变式，核对所有首选行。

## 运行记录

index01 召回 914 对。image01 至 image04 是重点原图核对页。build01 初稿，build02 加入多格面积、分配律等补查，audit01 通过。build03 补查差倍、凹口周长等，audit02 按原始时间、正误和题号独立复算通过。ui01 的断言把折叠项也算作默认展示图，改为只数可见图后 ui02 通过。table01 为最终精简表。各次输出独立保留，最终读取 build03、audit02、ui02、table01。

审阅者为 Codex。没有训练入口、损失、梯度、参数更新或语义评分。裁判调用数为零。现有验证只支持数据来源、匹配规则执行与记录一致性。数学标注精度、跨题库泛化、模型是否读到图形和 Content 收益仍待独立验证。
