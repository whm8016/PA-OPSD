# 训练用的 DeepSeek 示范说了哪些过去的事

从工作区根目录运行。只读训练材料。对 `dk_teacher128_20261220_r1` 的 `continue01`、`demo01` 和 `dk_joint42_128_20261220_r1` 的 `a02`、`b02`，核对完成回执、实际发送的 fit.jsonl 散列、逐人输入和参考正文。再绑定 [128 张公开卡的独立时间核查](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/rebuild01/verified.json)。离线逐稿检查，不调整模型或评分。

- 输出在 `outputs/pa_opsd/tutor_demo_history20_20261220_r1`。每次用新目录。本次 `deck01` 在写入结束状态时重复使用只准新建的文件名，已标失败。修复为开始、成功、失败分文件，正式清单用 `deck02`。
- [判据](判据.md)在逐份核对前固定。这一项事后追加，第一位审阅者已看过少量题例。两个会话各自读 115 份被替换的示范全文，未相互看标注，均为 AI。另 13 份沿用原文，不计为强教师示范。旧题题面、对错可核，具体旧解法没有原始记录。没有要求必须使用题号。
- 从 1 起按原行号标，一人一行，编号、两个代码、依据用空格分隔。第二位为 A 或 B 时，依据以连续原文开头，用全角竖线分隔，如 `71 SA 上次标数时，你是从起点开始｜未记录方法。`。交叉表按过程和旧题正误分开，原判不改，冲突不强行合并。人工反馈和形式测试分开保存。
- `summary.json` 为计数，`checks.jsonl` 为单次判读，`joint.jsonl` 为两次并列记录，`verified.json` 给出输入和文件摘要。同题出现多个孩子，只列作描述。不给程序的标注内容不由关键词推断。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_demo_history20 prepare deck02
python -B -X utf8 -m scripts.experiments.tutor_demo_history20 verify score01 deck02 marks01
python -B -X utf8 -m scripts.experiments.tutor_demo_history20 verify secondscore01 deck02 second01
python -B -X utf8 -m scripts.experiments.tutor_demo_history20.cross cross01 score01 secondscore01
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_demo_history20.py
~~~

`prepare` 只生成清单，另两个 `verify` 分别需要根目录下的 marks01.txt 和 second01.txt。四个测试核对内容和人号绑定、漏行、原文引句、两次判读配对及一致性系数边界。正文中提到的行为不能直接回填为学生真实经历。


### 拟定可核对的问题

`python -B -X utf8 -m scripts.experiments.tutor_demo_history20.examples examples02 cross01` 读取两次都认为有具体过程断言的 17 条及人工编写的 [建议片段02.json](../../../outputs/pa_opsd/tutor_demo_history20_20261220_r1/建议片段02.json)。逐份验证旧题号存在、结果可支持措辞、引文确实出自原稿。检查不能替代语义判断。本次只生成[示例表](../../../outputs/pa_opsd/tutor_demo_history20_20261220_r1/examples02/17个替代问法.md)和 review.jsonl，没有修改任何训练输入。

首个 examples01 读取交叉表的 q 字段时误用了 qid，写出前中止。保留失败记录和初版问题。修正映射，第 96 行改成明确问句，第 46 行允许只提做过。tests02 增补第五项，覆盖全部 17 人、缺行和错误编号拒绝。
