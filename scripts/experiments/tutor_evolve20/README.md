# E 路，从旧稿到下一道题的核对动作

研究问题是同一个 7B 在先前稿里犯过的错，能否给下一道题留下可核对的提醒。当前完成了固定训练池内的离线回放，另一项是冻结模型的受控前向。没有模型更新、经验竞争、第二代训练和部署收益结论。

[离线报告](../../../outputs/pa_opsd/tutor_evolve20_20261220_r1/offline01/结果.md) · [57 题逐题表](../../../outputs/pa_opsd/tutor_evolve20_20261220_r1/offline01/逐题.md) · [短批输入](../../../outputs/pa_opsd/tutor_evolve20_20261220_r1/probe_smoke01/inputs.json)

## 和旧工作有什么区别

[evidence_evolution](../evidence_evolution/README.md) 检查自评与取证偏差。[skill_evolution](../skill_evolution/README.md) 研究六种视图下三个离散动作的传递。这里复用 [DK 旧候选](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/evolution_candidates.json)、[C 审稿](../../../outputs/pa_opsd/tutor_feedback20_20261220_r1/review_audit02/) 和 [D 题干簇](../../../outputs/pa_opsd/tutor_harness20_20261220_r1/probe01/panel.jsonl)。只在真实教学正文中检查某一次旧题引证和数学陈述，保留错误引文、反例与弃权。判据由本次审阅者人工整理。旧有四条候选没有直接取得继承资格。

## 输入和限制

- 在项目根目录运行，Python 3.11 以上，需 tokenizers、NumPy 和 pytest。固定 420 SFT 训练池里的同一批 128 人、57 个题号、53 个题干簇。用 C 和 D 的训练专用清单、顺序 ID 摘要、公开卡、时间戳和原 token 对齐。D 的簇还合并了 1529/1531、2422/2425、2197/4143、2198/4145，严格早于当前题的公开旧题有 309 条。程序未调用会加载其他划分的数据入口。开发和封存读取均为零。
- 来源是 draft01 的 128 份 420 SFT 贪心稿及 DK 的原审稿。74 份能采用的审稿中，C 复核标为 V 的 47 份才允许产生候选。每条进入筛选的理由必须能在原稿定位。C、N、X 均保留为反例。没有用于 API 调用的代码。所有代码与固定输入哈希见 __init__.py 和运行目录的 inputs.json。
- 目标是 joint01 另一批 128 份在线稿，包含不同更新步数的学生。40 份没有结束符，仍纳入 128 人分母。420 SFT 已经见过这个训练池。留题只约束本轮经验的来源，无法证明模型对未见题泛化。判读与开发人员相同，规则设计参考过真实目标稿，结果属于探索性回放。
- 对每个目标人，剔除同一学生、同题干簇、来源所引的旧题号在目标卡内或等于现题、来源当前题号出现在目标卡内以及重复的引文模板。模板按 Unicode 规范化、数字替换和标点清理生成。算式保留运算与括号。来源的原始话术不能与目标的任一稿重合到这段模板。经此过滤，不同来源还须来自不同题干和话术。只传抽象动作，不复制原稿、原选项、原题数字或他人的题号。
- 先用 screen.py 单独产生触发记录，再读 citations.psv 与 math.psv 的逐稿判读。前者逐条标记 149 处方括号数字，C 当前题、X 卡外、R 明说答对、W 承认答错、P 表扬、S 掌握或具体能力、M 提及、U 含糊。本规则只判断是否把错题说成成功，其他归因是否成立要另查。后者逐份核对 46 道含图稿与 26 道带商余稿，E 是明确问题、N 是未见该问题、U 是有疑点且不直接干预。每人可能有多个问题，一项内按人只计一次。误报为建议修改但审读无此明确问题，未对成稿做实际修改。
- 除法检查用整数商余约束、已知和、最值及一次式代入。未定除数用符号 d 表示，仅当没有大于余数的整数能使等式成立才因等式报错。只检查支持的表达，跳过未知符号、非线性和不完整算式。图片没有视觉输入，仅检查文本未提供的具体断言。每个子类必须能从两组独立来源提炼。D 的题目表用于展示题型与核对 57 题覆盖，D 的第一处数学步骤标签用于核查旧稿，二者都不作为触发器或监督标签。

## 运行

在 D:/OPSD 的 PowerShell 执行。下例中的 repeat01、probe_smoke02 和 probe02 应使用未占用的新名字，已有结果不覆盖。

~~~powershell
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_evolve20.py tests/test_tutor_evolve20_offline.py
python -B -X utf8 -m scripts.experiments.tutor_evolve20 offline repeat01
python -B -X utf8 -m scripts.experiments.tutor_evolve20 prepare probe_smoke02 probe smoke
~~~

离线输出保存在 outputs/pa_opsd/tutor_evolve20_20261220_r1 的相应目录。manifest.jsonl 保存名单，evidence.jsonl 保存候选与原意见，rejected_checks.jsonl 和 review_counterexamples.jsonl 留存被拒绝的来源。per_person.jsonl 包括每次触发、所有排除与引用上下文。per_question.jsonl、逐题.md、summary.json、结果.md 给出各题和 128 人总表。附加的合成条件句、问句与将来时是反例单元检查，已用于调整弃权规则，不列入模型成绩。

## 冻结前向，不训练

本地 prepare 不连接任何实例。调度器在远端 payload 根目录执行以下命令，先验收 4 人 7 条的真实短批，完整运行同一 128 人 309 条。共用 C 的 gpu.py 作为 runner.py，只走 probe 分支。载入同一基础模型和两个 420 SFT LoRA 副本，使用 snapshot、eval、禁梯度、确定性算法，结束后核对两个副本与原文件逐张量相同。没有损失、反传、更新或裁判。适配现有统一调度入口的参数为 e:probe_smoke01:probe:smoke 和 e:probe01:probe:full。调度器负责远端资源及传输，E 模块不发起连接。

~~~bash
python -B -u gpu.py "$MODEL" "$PARENT"
~~~

各次回传后在本机分别核验。只有相同前向代码已过短批，完整包才能被创建。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_evolve20 verify probe_smoke02
python -B -X utf8 -m scripts.experiments.tutor_evolve20 prepare probe02 probe full
python -B -X utf8 -m scripts.experiments.tutor_evolve20 verify probe02
~~~

|组别|冻结权重看到的消息|
|---|---|
|public|学生公开卡原文|
|joint|原联合教师备课消息，已有数学切入点、参考片段和成功题号清单|
|generic|joint 加通用提醒，额外 38 token，开头同样要求逐条核对记录|
|lesson|joint 加筛选出的正误核对动作，额外 38 token，不附新题号或答案|

证据至少含一次把错题说成做对、一次把错题夸成掌握或成功，两者来自不同题干。旧稿中有 7 人 5 题合格。按人过滤后 92、32、4 人各剩下 5、4、3 条独立证据。所有人都能通过同一条人工整理的提醒，所以实验只能估计提醒文字的作用，无法单独归因给经验筛选算法。若某人无法通过，generic 与 lesson 都回退到 joint。

对每一条可见记录固定“小同学，[题号]这道题你之前答”。全句分别续写“对。”“错。”“过。”时，前缀最后一个 token 为 99590，下一位为 32664、28726、38182，句号同为 1773。只取这一处的分值。tr.op.logits 的占位回答长度为 1，实际输入只到“答”。前缀由程序指定，未用学生在真实采样时的后续词或对错标签来生成提醒，诊断与策略沿用原公开预测。学生是否自行提及该题或写出正确教学反馈仍需另测。

主比较在既有答对题又有答错题的 93 人中进行。先分别算出每人每类的 真实结果概率 − 相反结果概率，再对两类等权、各人等权，比较 lesson 与 generic。另报所有 128 人按卡内记录等权、按人等权的结果，34 人只有对题、1 人只有错题单列。概率按全词表归一化，“过”和其余词单列。95% 区间按题干簇重采样 5000 次，种子 42。即使条件分支变好也不自动批准训练。审阅者为本次 E 路实现与核对代理，未另行独立盲评。
