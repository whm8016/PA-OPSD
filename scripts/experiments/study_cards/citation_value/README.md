# 旧题号来自可见记录吗

[实验目录](../../../../outputs/pa_opsd/citation_value_20261216_r1) · [结果](../../../../outputs/pa_opsd/citation_value_20261216_r1/结果.md)

2026-12-16。Qwen2.5-7B-Instruct NF4，联合 42 与从相同起点继续 11 步的时间词固定位置组。只做冻结读出。正式原题号和编号干预分开，干预不提交 LongTutor。所有命令在项目根目录用 `python -X utf8 -m scripts.experiments.study_cards.citation_value.<模块> <参数>`。输入来自 time_binding、math_weight、dual_transfer、lesson_rank 等已归档文件及指定本地分词器，沿用原固定开发集。脚本保留归档依赖，以新阶段目录复跑，不覆盖已有结果。

| 模块与参数 | 数据流 |
|---|---|
| pack pack01 | 核对 14 组同人原卡输入、模型版本和生成预算。去重，打乱无编号文本。 |
| freeze freeze01 | 在人工复核过的匿名清单哈希上固化分类。换语料需要重新盲审。 |
| score score01 | 仅读取同版旧分，保留缺分。算同人差、加写作来源固定效应和各层缺失边界。 |
| ground ground01 | 回查当前卡、每人 199 条历史及参考回答。 |
| audit audit01 | 枚举缺失端点，以另一套最小二乘重算六个比较，并复核编号在固定训练样本中的出现。 |
| natural natural01 | 同一输入下，核对联合 42 及两组时间词训练后的 420 份真实全文。 |
| panel probe_panel01 | 用种子 1216 生成同题共享的两种编号及是否展示记录的四种输入，映射表留在本地。 |
| stats probe_stats02 probe01 | 保留首轮首个严格断言失败 probe_stats01，列出相同提示出现差异的三对。 |
| stats probe_stats03 probe02 | 同批复核。核对适配器、原始分词、真实输入、逐批进度、空卡负对照和四视图。 |
| replay replay03 probe_stats03 | 从原始输出重新解析括号、编号和各组成对差，单列训练池未见编号。 |
| transition switch02 probe_stats03 replay03 | 同一个人由两次均答对旧题转为两次跟随新编号，额外排除原当前题号。 |
| view view02 probe_stats03 replay03 switch02 | 生成可离线筛选的核对页，含全部 1,947 份同人去重旧稿。 |

首轮对应 replay01、switch01、view01，分别传 probe_stats02、replay01、switch01。未通过同提示对照，仅作排查。页面验证用 `node tests/test_citation_value_view.js outputs/pa_opsd/citation_value_20261216_r1/view02/旧题号从哪里来.html`。

## 北邮入口

先核对现用实例、端口和权重配置，按接入指南在隐藏窗口运行，保存两路日志。该次实例为 21592，不可把该端口视为下一次分配。模块 `ship hidden outputs/pa_opsd/citation_value_20261216_r1/<阶段> <动作>` 使用无控制台的 SSH 和 SCP。原顺序 check01 check、probe01 start、check02 check、check03 check、probe02 start。check02 发现其他进程，check03 确认空闲后才启动。start 留存本地包及独立远程目录，自动监控、回传和验签。watch 只接回已有作业。probe01 使用 probe.py，probe02 用 joint.py 和同批复核约定，两者都作为独立包的 probe.py 运行。回传后用 `handover hidden outputs/pa_opsd/citation_value_20261216_r1 notify` 验签并检查空闲，提醒由用户停止和释放。

## 指标

首个完整方括号异题引用来自前 16 个自由生成词元。原 199 条中都没有的新编号加减一记 +1，另一版新编号加减一记 −1，否则记 0。对每人两版本平均，再用空卡减可见卡。固定组的变化减联合 42 的变化。空白、未引用、解析不到均留分母。区间按原题聚类重抽两万次，另有等题权重及逐人重抽。结果只对应两种编号、此批输入和当前适配器。prompt 中没有参考稿、分数、正确诊断或强制前缀。训练与能力边界见结果。
