# LongTutor 自动核验和修订

[本轮验收和失败样例](../../../outputs/pa_opsd/factedu_20261222_r1/审阅.md) · [同题盲审](../../../outputs/pa_opsd/factedu_20261222_r1/analysis01/结果.md) · [补查](../../../outputs/pa_opsd/factedu_20261222_r1/independent01/补查.md)。128 人已跑完，整包未通过。可复用的是自动生成候选和核验的程序，候选禁止直接入训。

[实验目录](../../../outputs/pa_opsd/factedu_20261222_r1/) · [预先冻结的判定规则](../../../outputs/pa_opsd/factedu_20261222_r1/预注册.md) · [调用账本](../../../outputs/pa_opsd/factedu_20261222_r1/calls/)

## 对新样本复用

在仓库根目录导入。输入是原始训练样本、对应的题目和历史窗口、XES 中该生的完整事件顺序及题库。固定名单和文件散列只用于复现实验。对单条新数据，按 evidence.extract 的参数传入与原数据相同的结构。complete 是调用方的有预算和日志的对话函数，参数为消息列表，只能返回正常结束的完整 JSON 字符串。使用北邮接入时见 batch.py 中的静默进程、凭据、超时和调用记账。

~~~python
from scripts.experiments.factedu.evidence import extract
from scripts.experiments.factedu.corrector import correct

row = extract(i, sample, source, current, previous, sequence, bank)
review = correct(row, complete)
~~~

1. 逐条核对样本、卡上可见题与原始时间序列。同刻、当前题重复、卡外或来源不明的记录不能当作证据。无效或重复选项只允许回顾题意。若给定的卡本身不符，拒绝处理该输入。
2. 对旧示范和教师私有后缀分别列出原子断言、证据键、支持或矛盾或未决标签和理由。证据集合仅含当前题文字与该人公开卡上先前的题目、时间、正误。题图占位符不提供几何事实。初审只给当前题文本，时间先后在本地核对。按证据键约束关联，不接受杜撰的键。
3. 将原始两份稿件、问题断言、证据和本地风险提示交给编辑。它选一个旧题事件并描述数学联系，无合适事件允许留空。程序根据该事件写入真实正误或仅提题意，后接两份不同的教学正文。自动核验题意描述和类比依赖模型，题名是生成的。一轮编辑后换空白对话重新评估两份候选。每人有三次模型调用。独立入口返回原始核验、候选、复查以及每路是否还有问题，仅供后续审查。
4. 应用 [FactCorrector，ACL 2026](https://aclanthology.org/2026.acl-long.2147/) 算法 1 的断言、证据关系反馈、修订后重新核验和未改善停止思想。[归档原文](<C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/ACL2026_FactCorrector_2026.acl-long.2147.pdf>)。本实现用可见证据和三值判读替代概率图后验，限一次编辑，旧稿和新稿均满分时允许保留新稿。数学、答案、下一步、高风险正则及历史开头均是本项目适配。支持比例是核验员拆出的合规断言数除以总断言数，不等同于论文原指标或真实正确率。
5. 在 128 人实验中另有第 4 次匿名配对审稿。自动候选散列先锁定，之后才从 reliable128/final01 读取旧逐条版。自动与逐条对照都按本轮判读。评审不读编辑理由和已有标签。四次对话使用同一模型，存在共性误判。未通过的自动稿仍参与统计。没有逐条稿的场景可以运行前三步，须另设独立评估后才能用于训练。

## 固定 128 人执行和复核

先核对 AGENTS.md 的划分与经费约定。运行目录由 batch.ROOT 指定，新实验需另设空目录，保留旧结果。init_run 在已有目录上会停止。以下是已用入口，前三行分别准备、启动原始核验、静默等待并依次执行 rewrite、verify、blind。若网关中断，先核对账本和当前进程，再按原始提示续跑缺失阶段。sequence 只允许从前一阶段全部完成的状态继续。任何有问题的候选都不得以重抽替代评估。

~~~powershell
python -X utf8 -m scripts.experiments.factedu.init_run
python -X utf8 -m scripts.experiments.factedu.batch original
python -X utf8 -m scripts.experiments.factedu.sequence
~~~

只读复核可使用以下命令。审计去掉 --partial 时要求全部完成。report 在完整复算成功后创建 analysis01，已有目录会阻止覆盖。

~~~powershell
python -X utf8 -m scripts.experiments.factedu.audit --partial
python -X utf8 -m scripts.experiments.factedu.audit
python -X utf8 -m scripts.experiments.factedu.report
python -X utf8 -m pytest -q tests/test_factedu_corrector.py tests/test_factedu_evidence.py tests/test_factedu_blind.py tests/test_factedu_guard.py tests/test_factedu_audit.py
~~~

rows.json 记录全部原文和证据。original、rewrite、verify、blind 保存各阶段请求和有效回执，calls 保存失败、技术重试和网关用量。只调用北邮 deepseek-v4-flash。首个非流式请求达到 4096 词元上限，初审续跑使用流式接收和 16384 词元上限。后续批次代码上限为 32768，各次实发设置见 `.claim`。北邮返回的长度终止与网关推理用量相关。静默启动，SDK 隐式重试为 0。

材料报告按部署正文的 512 词元预算统计示范长度，逐人准入仍按本轮预注册的 CE 目标上限 320（含 EOS）。本轮只核验材料。可靠性通过后，新的 140 人独立首答对照使用 512 词元，并为各组及 SFT420 共同起点核对同一公开输入、批量和解码设置。已有 192 词元首答只可复用于历史口径。

### 本轮实际调度和异常处理

初版解析只收单个证据编号。聚合历史描述可能涉及多条记录。对已结束的原始批次运行 python -X utf8 -m scripts.experiments.factedu.reparse，只接受正常结束、所有编号均实际存在的多证据完整 JSON，保留初次格式错误和解析回执。截断、缺字段、无正文的结果仍为技术失败。在相同阶段补跑只读缺失项。对已接受的候选没有重抽，离线审核重建每份输入并对比原始输出。

初次使用 sequence 的整批排队，随后停用该监控。为避免长请求阻塞，按已完成的学生启动下一阶段。每次命令都是一个独立批次，只处理前序结果已到、当前结果尚缺的人。每路使用独立进程锁，发起请求前原子预占名额。未齐批次记录当时可用的提示和全体缺失清单，离线检查要求先有该人的上一阶段回执。对照稿仅由盲审及其后的分析模块读取，必须先冻结全部自动稿。以下为分阶段入口。

~~~powershell
python -X utf8 -m scripts.experiments.factedu.batch original
python -X utf8 -m scripts.experiments.factedu.batch rewrite
python -X utf8 -m scripts.experiments.factedu.batch verify
python -X utf8 -m scripts.experiments.factedu.batch blind
~~~

answer_slots.exposed 是发现漏报后补做的独立核对，匹配填空题里直接填出的倍数关系。它不修改原始稿件，也不改动已经冻结的盲审规则。输出的原文只是核查线索。

### 复算本轮的分组和补查

原稿核验、修订、最终匿名对照始终逐人提交。自动候选的额外断言复核中，先按已完成的 18 人逐人提交，另 110 人按原名单顺序前后两半一一配对，用 duo 阶段每次处理两人。groups.json 在其首次请求前冻结。X、Y 两组证据分别加前缀，拒绝交叉或不存在的证据键。两人同属一个模型上下文，可能有相互影响。按组和按人的分母分开。调用日志按一次实际请求计一次，不按人数计算。

~~~powershell
python -X utf8 -c "from scripts.experiments.factedu import batch as b,duo; single={x['i'] for x in b.read(next(b.ROOT.glob('calls/verify_*/prompts.json')))}; pairs=duo.groups(b.load_rows(),single); assert len(single)==18 and [[m['i'] for m in g['members']] for g in pairs]==b.read(b.ROOT/'groups.json')"
python -X utf8 -m scripts.experiments.factedu.batch duo
python -X utf8 -m scripts.experiments.factedu.second_read
~~~

补查是读稿后的独立旁证。三个 Codex Agent 分头读原始匿名评审输入，保留每份记录、引文及理由。second_read 只重放逐字引文核实、归属和统计，不能重新生成评审意见。程序不会用这批判读改写任何材料。重试只因截断、断流、结构或引文无法校验等技术问题。交付中的调用账本逐次核对，包括重发。修订后期上限为 8192，双人复核后期为 16384，匿名核验先为 12288，触顶后尾批放宽至 32768，匿名阶段单人技术重试总尝试上限从 4 提到 7。全任务额度仍由全局账本约束。
