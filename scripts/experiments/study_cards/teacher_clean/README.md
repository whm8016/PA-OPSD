# 教师端复测与公开卡回放

[实验目录](../../../../outputs/pa_opsd/teacher_clean_20261219_r1/) · [对照预案](../../../../outputs/pa_opsd/teacher_clean_20261219_r1/预案.md) · [逐项结果](../../../../outputs/pa_opsd/teacher_clean_20261219_r1/result01/配对统计.md)

在项目根目录执行。只用训练池。panel 读取 plan_a_20261215_r1/inputs/epi420.jsonl 和 review420.jsonl、gold_evidence_first/inputs_v1 的 420 人记录、transfer420 的 build03 与上次 teacher420 的 plan02 学生清单。当前题结构取自 structure420 的 release。真实样本行从 1 计，原 review420 的 index 从 0 计。保留 199 条原始事件做回查，只展示严格早于本题的事件。C 与 E 的文本直接复放旧档。预测由上游给定，未生成完整三任务 JSON。N 和 M 提示长度按分词器匹配，通用对照也要求教师从两题提取联系。相同输入只在同一学生内部复用。按问题分层抽样，16 个无匹配保留在分母。

以下为本次目录名，复跑须用独立目录，不能覆盖。改实例时先核实 SSH 和公钥。程序从项目现有入口提取已核验的加载、分词和生成函数，GPU 的 payload 与收到的归档保留哈希。launch 在 Windows 上无窗口运行，常规进度看日志。每次写入均先核对 plan 和 audit。

~~~powershell
$m='scripts.experiments.study_cards.teacher_clean'
$env:PYTHONHASHSEED='0'
python -B -X utf8 -m "$m.panel" plan01
python -B -X utf8 -m "$m.audit" plan01 audit01
python -B -X utf8 -m "$m.launch" access access01 probe
python -B -X utf8 -m "$m.launch" access gpu01 run access01 plan01
python -B -X utf8 -m "$m.launch" snapshot short01 gpu01
python -B -X utf8 -m "$m.cards" cards01
python -B -X utf8 -m "$m.anchor" plananchor01 auditanchor01
python -B -X utf8 -m "$m.launch" access gpuanchor01 run access01 plananchor01
python -B -X utf8 -m unittest discover -s tests -p test_teacher_clean.py -v
~~~

anchor 在看到短批后增加，逐人复用 M，仅将通用切入点换成本题目标和关键步骤。54 人都跑，未评分。cards 是独立离线检查，用已复核的 209 对关系类别和本人的历史重新计算首选，仅在缺少相应记录且题对均无图时追加一条真实记录。只改候选副本。没有把跨题提示写进公开消息。该选择器依赖已整理的本地题对索引，新题上不保证有覆盖。

北邮 Content 调用只允许在取得当次授权后单独通过 launch grade 启动，参数为日志名、plan、gpu、带本次上限和 plan SHA 的授权标记。原授权仅限本轮，不可在未来实验复用。正式调用前验证回传、输入、诊断、显式授权与预算，发送前写入 claim，单次请求，不重试。只用 LongTutor 固定 ba40af3 的 _grade_content_with_gpt，输入参考与待评正文，北邮 deepseek-v4-flash，温度 0，2500 token 上限。回放只从归档响应构建本地模拟客户端。整体分不参与四维平均。

以下分析不需 API。analysis 写逐人原文、评分与按题区间，tables 写分组表与 T 原文，viewer 导出离线网页，check_view 使用无头浏览器核对宽窄屏所有组合。示例使用新目录名。

~~~powershell
python -B -X utf8 -m "$m.analysis" replay01
python -B -X utf8 -m "$m.tables" replay01
python -B -X utf8 -m "$m.viewer" replay01
python -B -X utf8 -m "$m.check_view" replay01 replayui01
~~~

追加试验只检验教师回复，不申请额外评分。abstract 复用 M 与 T，选出新规则可用旧题的 32 人与旧例 4 人，仅将旧题题干和备选项换成结构表的题型与所求。保留知识点、时间和正误。S 对应 M，U 对应 T。主实验、步骤与摘要三份回传各自核对绑定与分词。旧题摘要会丢失对象信息，不能假设引用始终真实。复核 48 人结果时，公开卡达到生成上限的 9 人只单列敏感性分析。

~~~powershell
python -B -X utf8 -m "$m.abstract" planabstract01 auditabstract01
python -B -X utf8 -m "$m.launch" access gpuabstract01 run access01 planabstract01
~~~
