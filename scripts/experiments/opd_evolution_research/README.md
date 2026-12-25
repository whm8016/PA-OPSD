# LongTutor 固定教师 OPSD 与自进化

2026-12-18。以 D:/OPSD 为工作目录。第三路单独写入 outputs/pa_opsd/opd_evolution_research/20261218_r1，每一阶段使用未占用的新名称。公开路径下的本轮目录为指向 %LOCALAPPDATA%/OPSD/outputs/pa_opsd/opd_evolution_research/20261218_r1 的联接，以免大文件占满 D 盘。原数据与其他两路的运行目录不改动。训练用固定教师。训练和本地审查不调用外部裁判。仅在第三路独立授权后对 28 人执行一次 Content，核销 157 次，不得自动重发。

[研究约定](../../../outputs/pa_opsd/opd_evolution_research/20261218_r1/研究约定.md) · [审查依据](../../../memory/AI训练代码审查流程.md)

从已存联合 42 训练轨迹里复原原始前缀，用人工校核的数学事实构造可复算的完整步骤对。来源是原训练池和既有逐句标记，当前没有独立教学价值真值。只在同一候选、同一生成前缀下对照教师上下文。受控读出与真实部署分开。

每阶段执行 python -B -X utf8 -m scripts.experiments.opd_evolution_research 模块名 新阶段名 其余参数。入口复用 step_state 的静默启动、配置快照和结果归档。SSH/SCP 沿用项目的公钥及主机指纹，并进行无窗口回环测试。远端操作依赖本次北邮实例，禁止复制旧端口到新实例。包、哈希、执行日志、退出码与审阅独立归档。

## 首轮教师核验

在相同 Python 环境里逐行执行下列模块参数，均在上面的包名前缀后。复现时用新阶段名，并将相应依赖参数一并替换。接入核验先确认当前端口、公钥、目录和磁盘，access.py 中端口为历史运行记录。probe_pilot01 未进入前向，02 发现投影分片影响 BF16 重现，03 为全词表同路径复测。人工校核表见 data/pa_opsd/opd_evolution_research/steps.psv。

    access access01
    bank bank02
    conditions view01 bank02
    partition roles01 bank02
    ship probe_pilot03 view01 pilot
    verify pilot_ok01 probe_pilot03
    ship probe_full01 view01 full pilot_ok01
    verify full_ok01 probe_full01
    score main01 full_ok01
    continuation follow02 view01 roles01

训练稿由联合训练旧策略逐批产生。本轮候选整串对数概率给出数学排序，先等题汇总再按题簇重采样。题库、统计、训练和部署判读彼此分开。角色隔离基于可见题簇。

## 从排序到自然写作

下面用已运行的名称表示依赖。同一命令中的第二个参数总是新的阶段名。完整生成依赖零更新小批，按下列格式展开。

    free free_pilot01 follow02 pilot
    free_check free_cert01 free_pilot01
    free free_full01 follow02 full free_cert01
    free_check free_ok01 free_full01
    blind mask01 free_ok01
    facts free_facts02 mask01 free_math
    reopen turn01 follow02 free_ok01
    opening first01 roles01
    longer first_long01 first01 first_ok01
    longer base_view01 first_long01 long_ok01 base

turn01、first01、first_long01、base_view01 都分别执行零更新小批与核验、整批与核验。blind 产出乱序原稿和分离的组别索引。data/pa_opsd/opd_evolution_research/ 下的遮组核查表首行是待核样本的 SHA-256，之后每行「起始编号 编码/理由 编码/理由 …」。不能在样本顺序变化后沿用旧标签。完整起草的第二次复核使用 tail，先验证与短稿的所有前缀相等，再对新增文字逐份核对，反映整稿判断。未作教学偏好、专家价值或学习效果标注。

    tail tails01 long_mask01 first_facts01
    facts long_facts01 tails01 long_math
    teacher_gate long_gate01 long_facts01
    lengths risk02 first_facts01 long_facts01
    sensitivity lex01 full_ok01 bank02
    join_checks link01 main01 free_facts02 turn_facts01
    ownership quotes01 turn_facts01 bank02
    no_grad_audit restore01 base_pilot01 base_cert02

## 训练和部署接口

- 两代对照的配方保存在[更新前约定](../../../outputs/pa_opsd/opd_evolution_research/20261218_r1/两代试训约定.md)。训练入口是 scripts/experiments/action_distillation/cycles.py 的 tutor-steps 分支，实作在 tutor_steps.py。freeze_code 取既有采样、LoRA 改变量与回读函数，保留原函数和来源的哈希，并在与远端相同的平铺目录中测试导入与入口分派。只有 stage 的离线签名包才能在远端开始。
- study 为新研究的启动器。参数依次为冻结代码阶段、教师选择阶段、代次 first 或 second、short 或 formal、种子、短批核验、经验准入。study_check 逐步复核所有配置、采样、监督和回传模型。正式训练不载入短批权重。
- 先执行 endpoint、deploy、witness。部署输入从原始上游、Harness 和固定状态表复核。matrix 编排对照，模型写法为 origin 或已核验阶段名，后者可用点号加逗号分隔的子集。free 命令的第五个参数传入同一 matrix 名，即 free 新阶段名 面板名 pilot none 面板名，整批为 free 新阶段名 面板名 full 小批核验名 面板名。free_check 比对首批词元及每人原消息。
- public_read 只在主机合并，关联旧的四类预测和真实写作，保留空结果。public_mask 只为纯文字题遮组。明确同一道题、逐字一致的核查才可通过 merge_review 复用。facts 解析核查表，paired_read 同时给出全量覆盖、成对变化和新题子集。图题保留完整回复。参见[读出口径](../../../outputs/pa_opsd/opd_evolution_research/20261218_r1/部署读出约定.md)。
- tests/test_opd_evolution_1218.py 可在本项目环境用 tests 新阶段名执行。历史失败分目录保留。单项离线四分类不调用语义裁判。

## 真实当前稿、经验筛选和二代训练

已运行的阶段名用于表示依赖。若要重跑，替换掉已有目录名和所有相应依赖。先检查 D 盘、实际结果盘和平台队列。远端使用共享实验锁，本地脚本使用静默子进程并自动归档，无需打开终端监控窗口。

    study short01 freeze02 choice01 first short 42
    study_check short_ok01 short01
    study fit4201 freeze02 choice01 first formal 42 short_ok01
    study_check fit42_ok01 fit4201
    prefix_match drift01 fit42_ok01 short_ok01
    geometry g4201 fit42_ok01
    study fit31401 freeze02 choice01 first formal 314 short_ok01
    study_check fit314_ok01 fit31401
    geometry g31401 fit314_ok01
    stop_signal stops01 fit42_ok01 fit314_ok01
    train_drafts fit42_mask01 fit42_ok01
    facts fit42_facts01 fit42_mask01 live_math
    train_drafts fixed_mask01 fit42_ok01 fixed
    facts fixed_facts01 fixed_mask01 fixed_math
    pair_train train_pair01 fixed_facts01 fit42_facts01
    fresh fresh01 fit42_facts01
    ship fresh_pilot01 fresh01 pilot none joint
    fresh_check fresh_cert01 fresh_pilot01
    ship fresh_full01 fresh01 full fresh_cert01 joint
    fresh_check fresh_ok01 fresh_full01

两组原稿都按相同的单人数学检查手册逐题复算，知道来源。fresh 使用原先独立核验的题级候选。focus 另读 focus.psv 绑定真实稿中可见的说法，肯定或排除先后顺序交叉。focus01 和 focus_base01 按 joint、base 分别运行，沿用 ship 的两步流程，每次用 focus_check 核验。此处 S 指针对稿中说法的数学核算，与 main01 的异题对照符号意义不同。切勿拼表。

    lesson screen01 fit42_facts01 lesson01
    free screen_pilot01 screen01 pilot
    free_check screen_cert01 screen_pilot01
    free screen_full01 screen01 full screen_cert01
    free_check screen_ok01 screen_full01
    blind screen_mask01 screen_ok01
    facts screen_facts01 screen_mask01 screen_math
    admit admit42_01 screen_facts01 lesson_claims fit42_ok01
    admit admit314_01 screen_facts01 lesson_claims fit314_ok01
    lesson_audit lesson_check01 admit42_01 admit314_01
    study g2short01 freeze02 choice01 second short 42 none admit42_01
    study_check g2short_ok01 g2short01
    second_trace g2trace_short01 g2short_ok01 lesson_check01
    study g2fit4201 freeze02 choice01 second formal 42 g2short_ok01 admit42_01
    study_check g2fit42_ok01 g2fit4201
    second_trace g2trace42_01 g2fit42_ok01 lesson_check01
    prefix_match driftg2_42_01 g2fit42_ok01 g2short_ok01
    geometry geo2_42_01 g2fit42_ok01

lesson01.json 包含候选、来源、对照和准入判据。screen_math.txt 与 lesson_claims.txt 材料在解组前完成，后者标 P 或 F 加斜杠和原句片段，必须能在原文去空白后找到。admit 只有通过才导出教学用教师端消息。第二个种子使用同一个验证判定和不同的本代起点。第二代会再为各自父代做短批。second_trace 核查第一步同稿、同学生、同示范及教师概率改变，后续只把稿子变化作为训练过程描述。

## 两代正式比较和公开读出

每步以阶段目录下的 config.json 和 code 为准。pilot 通过后再 full。g2fit31402 是原训练阶段排队超时后另起的运行，禁止复用上次阶段名。screen01 的成功和失败仅来自训练稿，两个种子共享该次筛选。首次运行后的命令索引见本轮 archive02/清单.md，含失败、入口、依赖和日志。历史语义请求仅可查阅，不作为自动复跑清单。

    study g2short31401 freeze02 choice01 second short 314 none admit314_01
    study_check g2short314_ok01 g2short31401
    study g2fit31402 freeze02 choice01 second formal 314 g2short314_ok01 admit314_01
    study_check g2fit314_ok01 g2fit31402
    deploy deploy01 endpoint02 roles01
    contract contract01 deploy01
    matrix students42_01 deploy01 HJ fit42_ok01
    free student42_pilot01 students42_01 pilot none students42_01
    free_check student42_cert01 student42_pilot01
    free student42_full01 students42_01 full student42_cert01 students42_01
    free_check student42_ok01 student42_full01

其余矩阵用同样流程。每次传入与任务表对应的权重清单，先核对全部张量及公共分词。完整部署 H、J 分别以第一代和第二代两种子、联合 42、移除适配器的基座比较。X 只补另一种开场。通过相同模型、样本、词元和生成参数复用 A、B、T、D。原公开输入 R、补充指令 I、替换卡片 F 只在起点核对。既有第二路评分不读取。

    matrix students314_01 deploy01 HJ fit314_ok01
    matrix gen2_42_01 deploy01 HJ g2fit42_ok01
    matrix gen2_314_01 deploy01 HJ g2fit314_ok01
    matrix originhj_01 deploy01 HJ origin
    matrix base_matrix01 deploy01 HJ base
    matrix originextra_01 deploy01 RIFX origin
    matrix opposite_01 deploy01 X fit42_ok01.live_42 g2fit42_ok01.lesson_42
    matrix baseother_01 deploy01 X base
    matrix firstother_01 deploy01 X fit42_ok01.ce_42,fixed_42
    public_read read06x deploy01 student42_ok01 second42_ok01 student314_ok01 second314_ok01 parent_ok01 bare_ok01 extra_ok01 opposite_ok01 baseother_ok01 firstother_ok01
    passthrough official06x read06x contract01 R I F H J X A B T D

passthrough 调原版 LongTutor 校验完整响应，再在本机核四分类。报告里 local_calls 是已有本地模型回答次数。非正文由冻结前置系统提供。public_mask 把同题同稿去重混排并继承先前已核记录。手册为本轮数学核查手册.md，标记文件置于同名数据目录，merge_review 回填旧记录后用 facts 核实。paired_read 复原每个配置每位学生，claim_public 的 mask、grade 和汇总分别对齐独立的过程断言检查。不得用字典或正则替代人工数学判定。新重复还会验证继承的键和原句。retell 限 H、J 的开头数字复述，encouragement 是事后单独的表扬模板描述。组名、遮组表、逐项标记和汇总的准确依赖见每阶段 config.json。

    release_join release01 bridge_ok01 demos01 screen01
    rules rules02 cases release01
    focus_bridge starts01 rules02
    support natural06x release01 read06x
    routing route02 pairs06x bridge_ok01
    release_score release_effect02 release01 pairs06x
    opening_cross crossed01 claims06x deploy01
    selection_mix reassign01 crossed01
    encouragement praise02 claims06x endpoint02
    attribution attr06x claims06x

将题干、历史、题号、时间和正误交给已有接口。第一路 handoff03 和第二路 package02、package03 的程序验证与学生自由输出独立汇报。对接先核版本、题面和可见记录，未覆盖处保留回退。重放第三路已授权子集只用已有返回，服务器式评分不得因复跑本地阶段而再次启动。

    budget_read content01 claims02j third_grade01 third_grade02
    content_official content_replay01 content01
    content_cross alignment01 content01 past03

## 数学材料和受控前缀

第一代 M 已有，N 只替换教师末段。mat_pre01 按数学材料单变量约定.md 对齐教师分词与学生提示，沿固定教师入口 study 传 material。每种子执行真实两步短批，study_check 后重置起点，再运行正式 8 步。示例为种子 42。种子 314 复用同一冻结清单。matdev42_01、matdev314_01 分别走前述 free 的 pilot、full 与遮组流程。

    materials mat_pre01 prepare fit42_ok01 fit314_ok01
    study mat42short01 freeze02 choice01 material short 42 none mat_pre01
    study_check mat42short_ok01 mat42short01
    study mat42fit01 freeze02 choice01 material formal 42 mat42short_ok01 mat_pre01
    study_check mat42fit_ok01 mat42fit01
    prefix_match mat42drift01 mat42fit_ok01 mat42short_ok01
    geometry mat42geo01 mat42fit_ok01
    matrix matdev42_01 deploy01 HJ mat42fit_ok01
    across across02 fit42_ok01 fit314_ok01 g2fit42_ok01 g2fit314_ok01 mat42fit_ok01 mat314fit_ok01

prior01 保留当前训练稿在数学命题之前的精确分词。首处分叉按实际 KL 原稿匹配。整句候选相对于真实训练输入会改变前向形状，另用原稿长度核对原值。step_read 在冻结起点及学生最终权重上，仅用对应的公开前缀，按同一形状复算原始 P，后续追加的检查不改变任何一组训练。

    before_step prior01 prepare focus01
    before_step prior_ok01 verify prior_full01
    before_step prior_report01 report prior_ok01
    prior_detail prior_detail01 prior_report01
    exposure seen01 fit42_ok01 prior_ok01
    observed obs_prepare01 prepare seen01
    observed obs_full01 ship obs_prepare01 full obs_cert01
    observed obs_ok01 verify obs_full01
    observed obs_report01 report obs_ok01
    observed_effect obs_effect01 obs_report01
    step_read step_bank03 prepare full_ok01 prior_ok01 obs_effect01 screen01 first_long01

中间的 pilot 和 verify 在运行清单中逐项列出。受控分数只作概率与机制分析，部署正文从不接收候选、参考答案或训练专用材料。各组用题等权、题簇成组重抽 10,000 次，两个种子先按同人平均，不把同一人复制为两个独立样本。

已执行的预算覆盖与浏览核查如下。输入 #10 为第十份样本，输入下标9 指向同一条。API 核算按实际独立请求。本地重复检查不追加调用。

    content_scope coverage01 claims06x content01
    public_view viewer06x pairs06x claims06x release01 natural06x content01 past05 praise02
    public_test test_view06x viewer06x
    tests tests19

## 最终数学材料、部署和完整步骤核查

以种子 314 为例，先用每组四人的真实公开输入前向读出，冻结验证后再由相同模型生成完整的 140 人。H 和 J 都没有训练专用提示。已有各批在 read08 合并，保留了起点、无适配器基座、两代及 N、M 两种材料。完整的遮组与复用记录见运行清单中的 dev_mask08、dev_mask08j、claim_mask08、combo08、combo08j、pairs08、claims08、past_mask08、past08。改动输入时不可复用不同原稿的标注。材料流程的转移表按未变的组内公开输入核对新增错误和真正改对。closeout 按逐题原文重新对齐推理、官方解析、查看器和已授权评分的对应关系，不联网。

    free matdev314_pilot01 matdev314_01 pilot none matdev314_01
    free_check matdev314_cert01 matdev314_pilot01
    free matdev314_full01 matdev314_01 full matdev314_cert01 matdev314_01
    free_check matdev314_ok01 matdev314_full01
    public_read read08 deploy01 student42_ok01 second42_ok01 student314_ok01 second314_ok01 parent_ok01 bare_ok01 extra_ok01 opposite_ok01 baseother_ok01 firstother_ok01 matdev42_ok01 matdev314_ok01
    passthrough official08 read08 contract01 R I F H J X A B T D
    attribution attr08 claims08
    replication rep08 pairs08
    rules overlap08 public rules02 claims08
    rating_stability stable02 claims08 attr08
    encouragement praise03 claims08 endpoint02
    public_view viewer08 pairs08 claims08 release01 natural06x content01 past08 praise03
    public_test test_view08 viewer08
    closeout public_close01 viewer08 test_view08 official08 read08 claims08 content01
    material_flow mat_flow01 claims08 attr08
    tests tests21

同一批已封存前缀复用同一对数学步骤。只在 GPU 读概率，禁止更新。原形状起点、小批重叠例和所有冻结适配器摘要都要一致。各组对照和题簇抽样在本机计算。

    step_read public_step_01 launch step_bank03 across02 pilot
    step_read public_step_cert01 verify public_step_01
    step_read public_step_full01 launch step_bank03 across02 full public_step_cert01
    step_read public_step_ok01 verify public_step_full01
    step_read public_step_report01 report public_step_ok01

用 linked01 在同一前缀上交叉检查教师原来改选正确句的那些位置和学生是否跟进。stable03 增加明确错误的逐文反转，兼容原有合格与过程断言。所有统计按已封存原文执行。handover 使用 SSH 对已回传文件逐件复查。inform 仅用于需要通知用户的最后一次空闲确认，不执行远端释放。新目录与新实例须重查地址、队列和前置清单。archive02 以状态、代码和运行时参数摘要核验运行，解释文档和 Word 导出另校验。

    transfer_steps linked01 public_step_report01 prior_ok01 full_ok01 obs_effect01
    handover handover01 public_step_ok01 inform
    rating_stability stable03 claims08 attr08
    tests tests22
    inventory archive02 final
