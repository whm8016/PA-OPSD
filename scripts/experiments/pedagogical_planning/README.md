# 第二路，教学动作、历史事实与正文

本目录包含两项独立工作。[第一项](../study_cards/error_followup/)按既定条件复核同人同题的正文。新研究把证据选择、教学计划、历史事实核对与最终讲解拆开。两者各用自己的结果目录，只有第一项使用本轮获准的 Content 请求。

**本轮已完成。** [140 人对照](../../../outputs/pa_opsd/error_followup_20261218_r1/正式结果.md)的 420 次已用满。新方法见[实测与审阅](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/正式结果.md)。接入时先读[第二路交付说明](../../../docs/pedagogical_planning/第三路接口与实测.md)，使用第一路 handoff03 和本路 package02。本文命令均用于核对历史记录。

## 复核已有试验

工作目录为 D:/OPSD，执行下列模块时，外层进程把配置、源码快照、日志、逐题记录和结束状态写入新的阶段目录。已存在目录不可重复使用。old 产物写在 [error_followup_20261218_r1](../../../outputs/pa_opsd/error_followup_20261218_r1/)，new 产物写在 [pedagogical_planning/decision_20261218_r1](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/)。不读封存集。

```powershell
$env:PYTHONPATH = (Resolve-Path '.codex_tmp/diagnosis_probe_deps').Path + ';' + (Get-Location).Path
python -B -X utf8 -m scripts.experiments.pedagogical_planning old checks decision_checks01
python -B -X utf8 -m scripts.experiments.pedagogical_planning old events decision_events01
python -B -X utf8 -m scripts.experiments.pedagogical_planning old legacy_accept decision_accept01 teach_full01 teach_check_full01
```

- 原生成由 error_followup 的 teach_ship.py、teach_check.py 承担，在已核实的同一联合 42 权重上贪心生成，批 4，每条 192 词元含开头。只读 choices03。原部署复用旧轨迹，先抽 4 人复现。原诊断固定，报告四分类离线核对。
- 原 mask.py 隐去组别及开头，训练池与开发组分开。训练池固定 12 人，两份稿第一个本题数学决定按 A 留给学生、H 给出操作、N 无法归类记录，7 人及以上同时符合 AH 且反向未过半才继续。对开发稿用 blind_review.batch 顺序记录，每段不超过 30 份。封存 280 份记录后用 mask.py 恢复配对，保留所有不服从与截断稿。原部署另审。详见[逐稿核查约定](../../../outputs/pa_opsd/error_followup_20261218_r1/逐稿核查约定.md)。
- 仅从 140 人原部署、先问、先提示三种正文准备一份共享账本。同人相同正文只计一次。正式评分需对应本轮明示授权及独立的逐题验收回执。judging_gate 检查准备好的账本，不发请求。原 start_content.py 与 official_content.py 执行，限定北邮 deepseek-v4-flash、总计最多 420 次、失败不重发。勿以复现实验为由重置账本。
- judging_check 断网回放存档回复，paired 固定同一人的得分按冻结策略选稿。按 140 人全分母计算，原函数返回的 overall_score 单列。四项均值为补充。题簇整体配对重抽，主比较三项校正，另列严格时序、策略改变、两种统一动作和同题匹配。详见[生成中锁定的分析口径](../../../outputs/pa_opsd/error_followup_20261218_r1/生成中预锁定的分析口径.md)。
- 单元测试在 [tests/test_pedagogical_planning.py](../../../tests/test_pedagogical_planning.py)。本路没有训练损失、反传、优化器和权重更新。任何程序对事实的保证、内部选择准确率都要和教学质量分开报告。

## 和第一路对接

events.py 先核对[第一路锁定的题库、时间线及来源](../../../outputs/pa_opsd/student_state_research/20261218_r1/lock01/)。查找键由样本标识、当前题和时刻组成，旧记录还须核对学生、事件序号、位置、题号、时间、正误和题簇。只允许严格更早的事件。完整数学关系覆盖有限，图示或部分编码不可当作已知。


## 新试验复现

[协议](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/实验约定.md)包含人群和对照。各行示范同一模块后的参数。命令头为 `python -B -X utf8 -m scripts.experiments.pedagogical_planning`，环境与上文一致。以下是已经使用的阶段名，只能查阅，不要向已有目录重发。独立重跑需要一并替换被引用的阶段名，依次验证上一阶段成功且快照散列一致。没有评分接口。

```text
new cohort cohort02
new validate validate01 cohort02
new panels panel_train01 plan train validate01
new panels panel_dev01 plan dev validate01
new math_cards equations02 cohort02
new panels math_train01 math train validate01 audit_train01 equations02
new panels math_dev01 math dev validate01 audit_dev01 equations02
new panels speech_train01 speech train validate01 audit_train01
new panels speech_dev01 speech dev validate01 audit_dev01
new turns turn_train01 panel turn train validate01 audit_train01
new turns turn_dev01 panel turn dev validate01 audit_dev01
new state_release version02
new release_check binding02 version02
new structure struct_train01 train version02
new structure struct_dev01 dev version02
new handoff handoff01 teacher_train01 binding02
new checks checks02
```

plan 是单次受限五选，turn 是多轮单项问答，speech 写作，math 计算完整候选等式对数概率。每次实际调用前查空间、队列、地址、公钥、GPU 身份，先用真实脚本确认无控制台。训练池只调试，不更新。开发运行要求相同方案有已验收的训练侧短批。单次、逐项和题面结构的散列分别锁定，修改协议要重建两份清单。

```text
new locked access04 check
new locked pilot_math02 launch access04 math_train01
new receipt audit_math_train01 pilot_math02
new teacher_evidence teacher_train01 audit_math_train01
new locked full_math01 launch access04 math_dev01 audit_math_train01
new receipt audit_math_dev01 full_math01
new teacher_evidence teacher_dev01 audit_math_dev01
```

`launch` 是真实远程调用。locked 复用传输工具，持有共享锁后再检查计算进程和显存。模型为冻结联合 42，计划和等式组保留真实前缀与合法词元，写作组保留每稿原文、结束符和是否触发程序守卫。receipt 重新构造消息、词元与备选项，核对回传散列、权重前后、输入长度与位置。动作采用各选项合法集合上的贪心，同时记录未屏蔽首选和合法概率质量。正文评分、官方解析、训练或参数更新都不属于这些命令。

旧版接入从 [第一路当时发布的只读目录](../../../outputs/pa_opsd/student_state_research/20261218_r1/handoff02/release/README.md) 读取。state_release 以实际学生、题目、截止时刻和事件位置核验版本，不跨版本复用题簇标签。release_binding 向模型只给代号、结果、共同关系和支持批数，服务端重查有权限的事件。release_check 以总组合数检查程序，不能用它作为模型准确率。结构输入的来源与验收见[题面结构补充](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/题面结构补充.md)。同前缀数学核对取旧版 [delivery](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/handoff01/delivery/README.md)。


## 更新后的入口和回放

[运行阶段和完整参数](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/archive02/阶段记录.md)从每份快照配置提取。失败保留原日志。新接入用第一路 [handoff03/release](../../../outputs/pa_opsd/student_state_research/20261218_r1/handoff03/release/README.md)，不要将旧版样本的题簇标签或回执混入。离线研究入口使用 Python 3.11 以上及项目现有依赖，实测 Windows Python 3.14.6。交付程序单独在隔离解释器下验过，无模型和裁判依赖。

- 合并结果前按人、当前题、截止时刻、事件索引核验。题面结构与步骤用 structure.py、step_arithmetic.py、step_writer.py 和 step_check.py。固定教师证据分为完整等式与已生成前缀两类，分别由 teacher_evidence.py 和 part_transitions.py 读出。正文与引用的人工记录先由 body_review.py 撤去条件再锁定，spoken.py 在恢复配对后汇总。
- 旧版的连写、逐项、字母换义、代号换名和换序结果见 decisions.py、position_report.py、mapping_analysis.py。对同一 140 人已有分数的同题连续值排查使用 within_question.py 和 order_sensitivity.py。只在原对照内检查排序，不能把旧分转给新系统。
- 新版的完整句和简写在同一对话前缀比较。下面是[预先写明的补充约定](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/中文选项约定.md)对应的历史参数。最初的训练侧回放把年龄题固定成开发题号，改为按划分核对后在 lex_train_replay02 通过。下列两个 launch 在实机执行过，查阅回执无需重发。

```text
new fresh latest01 version02 binding02 steps02
new package_service package02 latest01
new isolate isolated02 package02
new phrases lex_train01 train latest01
new phrases lex_dev01 dev latest01
new locked pilot_lex01 launch access04 lex_train01
new phrase_check lex_train_audit01 pilot_lex01
new phrase_report lex_train_report01 lex_train_audit01
new phrase_output lex_train_read01 lex_train_report01 steps02
new rehearsal lex_train_replay02 lex_train_read01 isolated02
new locked full_lex01 launch access04 lex_dev01 lex_train_audit01
new phrase_check lex_dev_audit01 full_lex01
new phrase_report lex_dev_report01 lex_dev_audit01
new phrase_output lex_dev_read01 lex_dev_report01 steps02
new rehearsal lex_dev_replay01 lex_dev_read01 isolated02
new evidence_contrast aligned01 lex_dev_replay01
new feedback_handoff handoff02 lex_train_audit01 package02
new casebook casebook03 spoken01 decision_dev01 struct_results01 part_dev02 binding02 steps_match01 replay01 lex_dev_replay01
new casebook_check casebook_ui04 casebook03
new checks checks06
new archive_audit archive02 checks06 spoken01 steps_match01 replay01 casebook_ui04 pos_dev_report01 part_dev02 struct_results01 latest01 isolated02 order01 weight01 lex_dev_replay01 aligned01 handoff02
```

- [package02/delivery](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/package02/delivery/README.md)提供本机 Harness。它对已核题目允许写第一步，其他题回退。调用方负责权限验证，只给规划模型 public() 的内容，另存原选择、拒绝和实际展示。含图题未获得视觉信息。旧版 handoff01 是数学机制回放，最新 [handoff02](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/handoff02/delivery/README.md) 是本路训练池单词元对照。不要把后者和第一路同名历史目录混用。
- [新交互页](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/casebook03/从状态到讲解.html)可离线查看。两版学生有交集，只能在同一人同一题条件下配对。看 [archive02](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/archive02/verified.json) 时，阶段总数只计本入口在归档前已产生状态文件的执行。另核对先前的回传、盲审、人工标签、评分和交付包。读取归档不打开在线评分客户端。


## 数学起点的独立复核

原程序的 O、C 和 L 在 A、H 条件下主要通过开场区分。追加 [起点复核](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/数学起点复核约定.md)后，[交付副本](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/package03/delivery/README.md)同时提供 Harness 和 FocusHarness。使用同一批输入、同一模型计划和相同的绑定。新类只改变 A 或 H 下的所求量和条件起点。题面关系按 20 道题封闭核验，原语义评分没有使用这两个类。

[逐题记录](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/package03/逐题检查.md) · [交互页](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/focus_board01/教学第一步.html) · [原计划回放](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/focus_pairs01/并排回放.md) · [最新命令和失败记录](../../../outputs/pa_opsd/pedagogical_planning/decision_20261218_r1/archive03/阶段记录.md)

以下是已执行过的本机参数。focus_audit 以 package02 的实际只读资源加载静态题面。focus_pack 只可发布已看过的指定文本散列。若更新话术，另行复核并记录，不能沿用此次审阅凭据。focus_isolate 使用独立解释器，比较所有 67,392 个同一提议下的两版主体和历史引导。focus_results 另读原来的模型动作，旧实验不得拿旧代号查询新版本。focus_ui 在 1,320、390、320 像素宽度核对实际文本和页面。最终 43 项测试通过。archive_audit 只离线核对既有清单和评分。

```text
new focus_audit focus_draft05 latest01 package02
new focus_pack package03 focus_draft05
new isolate isolated03 package03
new focus_isolate focus_isolated01 isolated03 lex_dev_replay01
new focus_results focus_pairs01 focus_isolated01 steps_match01
new focus_view focus_board01 focus_pairs01
new focus_ui focus_ui01 focus_board01
new checks checks09
new archive_audit archive03 checks09 spoken01 steps_match01 replay01 casebook_ui04 pos_dev_report01 part_dev02 struct_results01 latest01 isolated02 order01 weight01 lex_dev_replay01 aligned01 handoff02 focus_draft05 package03 isolated03 focus_isolated01 focus_pairs01 focus_board01 focus_ui01
```
