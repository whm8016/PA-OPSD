# 用 OPD-Evolver 的执行器蒸馏 LongTutor 诊断

## 标注历史引用的零更新验证

[citation_prompt.py](citation_prompt.py) 在固定开发集上配对比较不加摘录、突出标注引用和突出同学生的其他历史。先做两组短批并离线核对，再做 74 题；仅评 Diagnosis。冻结范围、输入输出、运行命令和当前结果见[74 题审计与复现](../../../outputs/pa_opsd/citation_prompt_dev74_20261211_r2/README.md)。

## 从错例验证历史证据

[evidence_intervention.py](evidence_intervention.py) 先检查同一模型看到历史原文摘录后，官方 Diagnosis 是否改变。用同一批题对比基座、420 题最终 OPSD。两者各有原提示、同知识点摘录、其他知识点摘录三种输入。原提示沿用已核验的官方预测和评分，两种新提示均自由生成完整的官方 JSON。

本次选择纯文字的回忆失败和步骤错误开发题。程序以当前题知识点列表末两项为候选，优先匹配在本人历史中较少见的共享标签。对照记录与当前题所有知识点标签无交集。每题选两对不同历史题号，均严格在先。每对作答正误一致，两次作答相隔至多七天，长度差至多为相关记录 token 数的 20% 或 4 token（取较大值）。两组保留原 199 条记录，只额外重复显示两条；重复段标题完全相同。筛选不读取模型回答，开发金标只用于固定类别配额和评分。标签相关性不能保证该记录能解释当前错因。两类、纯文字、有可配对记录的样本只用于探索。

从仓库根目录运行。准备时使用固定 Qwen 分词器。Linux 示例中的 TOKENIZER、MODEL、ADAPTER、BUNDLE 和 PACKET 分别是分词器目录、已核验基座、420 题最终 LoRA 目录、原始官方 140 题 bundle 和准备好的新数据目录。新评分可在本地用北邮同版裁判完成。

```bash
export PYTHONHASHSEED=0
python -m scripts.experiments.opd_evolver.evidence_intervention prepare --tokenizer "$TOKENIZER" --out "$PACKET"
python -m scripts.experiments.opd_evolver.evidence_intervention run --bundle "$BUNDLE" --model "$MODEL" --adapter "$ADAPTER" --packet "$PACKET" --out outputs/pa_opsd/evidence_intervention_generation_r1
python -m scripts.experiments.opd_evolver.evidence_intervention score --bundle "$BUNDLE" --packet "$PACKET" --generated outputs/pa_opsd/evidence_intervention_generation_r1 --out outputs/pa_opsd/evidence_intervention_score_r1
```

输出的 training_case_pairs.jsonl 含固定 420 题训练池中基座误判、正确对照片段及标注理由里能够核对的历史引文，仅供归纳经验。开发生成入口仅读各组 inputs.jsonl、queries.jsonl。plan.json、audit.jsonl 分别记录输入文件摘要及逐题提示长度和引用位置（从 0 开始）。paired.jsonl 保留各组逐题标签和官方判对结果，逐组官方全量输出见各自的 official.metrics.jsonl 和 official_summary.json。先逐题看相关记录是否比原提示、对照记录多改对，又把哪些已答对题带错。归纳出的经验要在另留的题上验证，才能考虑用于 OPSD。已完成本地准备，真机生成与评分待做。

锁定作者仓库 [bingreeky/opd-evolver 的 8e563eda](https://github.com/bingreeky/opd-evolver/tree/8e563eda420581043132a69be50241bfe05e881a)。快循环沿用作者的反思模板。执行器调用原版 AWM 数据加载器、经验排序、输入构造器和 OPSDTrainer。项目代码负责诊断任务投影、分组、准入和审计。作者公开版的示例环境为 AWM，加载器也把任务标记为 awm；两组相同。项目未复现完整论文的多轮调度。

在仓库根目录准备新运行。输入取固定 Gold 560 训练池中适用的文字题，排除与开发池相同的学生、题号和题干。源样例 8 条、准入 16 条、更新清单 72 条按相同规则隔离。归纳、训练与诊断均读取固定 LongTutor 样本的完整历史原文，保留同时间戳记录及原始顺序。引用作为严格在先证据时另验时间。正式开发提示保留官方完整历史。

```bash
python -m scripts.experiments.opd_evolver.prepare "$RUN/input"
python -m scripts.experiments.opd_evolver.fast --upstream "$UPSTREAM" --model "$MODEL" --input "$RUN/input" --out "$RUN/fast"
python -m scripts.experiments.opd_evolver.fast --upstream "$UPSTREAM" --model "$MODEL" --input "$RUN/input" --case-from "$RUN/fast" --out "$RUN/case"
```

固定 Qwen2.5-7B 先完成来源题，从第一条误诊调用作者反思模板，保留原始输出和第一条 tip。无候选会单独记录。快循环生成保留提示摘要、原文和全部失败。三组在相同的 16 条准入样本上比较无记忆、旧案例与提炼经验。总量门槛看净修正和四类 Macro-F1 均为正；首跑汇总后另加目标类净修正，分别保留两种判定。未获正式准入的经验可用于四题工程短批，保存在 shadow_memory。其结果只用于检查训练实现。旧案例长于经验，不作等长比较。

```bash
for arm in gold both; do
  python -m scripts.experiments.opd_evolver.executor --upstream "$UPSTREAM" --model "$MODEL" \
    --data "$RUN/input/update.jsonl" --score "$RUN/fast" --out "$RUN/smoke_$arm" --arm "$arm" --count 4 --engineering-smoke
done
```

两组均以裸基座为固定教师，使用同一 LoRA 初始化、学生自采样、全续写 JSD 和 2 题梯度累积。both 在教师的参考诊断之外读取作者排序得到的经验。单张北邮 4090 D 关闭 vLLM，使用 SDPA。工程短批产生学生适配器、原始续写、输入 token、梯度和权重回执。实际使用的配置及恢复过程在 [首跑目录](../../../outputs/pa_opsd/opdevolver_20261208_r1/)。

`eval_smoke.py --bundle DEV_SUBSET --model MODEL --adapter ADAPTER --out NEW_DIRECTORY` 使用固定 LongTutor 原脚本和本地 HF 生成，归档各次完整响应。子集目录包含原版 upstream、无答案的 queries.jsonl 与完整历史 inputs.jsonl。关闭外部经验，两组相同题目、零温度和 3000 token 预算。四分类的本地复核注明“诊断单项离线复核”，无效样本留在分母。

## 经验归纳的样本量与模型对照

### 48 例独立读入与归纳（本次执行入口）

在项目根目录执行以下命令。每次另建运行目录。例数、题目、开发面板和固定基座沿用下文的 24 对方案。

```bash
RUN=outputs/pa_opsd/opdevolver_case_notes_new
python -m scripts.experiments.opd_evolver.attribution freeze "$RUN" --case-notes --with-definitions
python -m scripts.experiments.opd_evolver.attribution bupt "$RUN"
python -m scripts.experiments.opd_evolver.attribution gpu-check "$RUN"
```

模型逐例读取全部历史、当前题、旧预测和金标，写下个案观察并指出至多两个历史题号，也可明确记为证据不足。程序回查题号、时间、结果和知识点。四个北邮请求可并行。输出失败时预算按 4096、8192、16384 token 递增，分别记账。按冻结顺序汇总前 1、4、24 对的全部观察，每档独立生成规则；每条规则只能引用该档观察中已核对的记录。单个案例失败会保留原因，其余案例继续，缺记录的档位保留为无效。两个后端的预算不同，因此归纳模型比较包含预算差异。逐例独立提取加汇总是本项目对诊断任务的实现。

`note_*.json` 保存每例提示、每次预算与回答，`coverage.json` 保存覆盖数和失败编号，`synthesis_*.json` 与 `pairs_*.json` 保存各档归纳。若服务故障，可将原 plan.json 原样复制到新的运行目录，执行 `attribution bupt 新目录 --reuse-from 原目录`。程序按方案哈希、写作者、逐例提示和原始输出重新核对，只复用通过校验的个案。阶段目录存在时拒绝覆盖。证据不足是有效观察，会进入汇总。

同一题号在历史中出现多次时，会保留每次严格在先作答的真实时间、正误和完整知识点。直接引用持续无效时，模型再次收到原例全文和一张按时间过滤的题号索引表，可指向表内任一题，或明确返回空列表。六条示例按技能重合与最近时间计算，两种结果同权。索引式重读单列在个案的 `reader` 字段，原始失败与修复来源分别留档。不同读法的输出共同用于规则验证，其收益需在固定开发面板上实测。

gpu-check 显示 paired_inference 时，按下文运行 evaluate-primary。三组在同一批 86 道开发题上配对，仅作诊断单项离线复核。

### 逐例连续修订（历史入口）

当前入口先做经验归纳与诊断单项离线复核。固定训练池 560 条。新来源使用其中有固定前缀四分类存档的 420 条。按哈希锁定旧预测，只取关闭 LoRA 的基座列 `base`，按 ID 核对训练金标。排除空前三问前缀、当前题有图、与整个开发集重叠的记录。在 35 条回忆失败误判步骤、110 条步骤错误判对的候选中，先保留独立误诊，再按种子 42 从判对题中取等量对照。各例的学生、当前题号、题干均隔离。最终 24 条误诊与 24 条命中。两类例子成对计数，各对无需同知识点。

两名归纳者分别为北邮 DeepSeek V4 Flash 与冻结 Qwen2.5-7B-Instruct。每次只送该例的完整 199 条历史、当前题、存档预测和金标，另外送上一版归纳，以及误诊和命中各自最近已读案例的一条可追溯历史摘录。摘录优先同末级知识点，再按时间取最近；两种结果同权。每 1、4、24 对保存结果，可回答证据不足。错误引证允许重试一次并保留两次输出，仍无效则记下中止位置。各检查点共享较小样本的读入和响应；增加案例也增加了归纳迭代次数。引证校验仅核实事实字段，对推理成立与否仍需验证。

从项目根目录运行。已冻结的一轮可以从 bupt 开始。

~~~bash
RUN=outputs/pa_opsd/opdevolver_expanded_new
python -m scripts.experiments.opd_evolver.attribution freeze "$RUN" --with-definitions
python -m scripts.experiments.opd_evolver.history_coverage "$RUN"
python -m scripts.experiments.opd_evolver.attribution bupt "$RUN"
python -m scripts.experiments.opd_evolver.attribution gpu-check "$RUN"
~~~

前三阶段可在本地通过北邮网关完成。gpu-check 复核运行与冻结方案的哈希，并检查 24 对主条件最终引证。若 gpu_needed 为 true，复制 plan.json 和带状态记录的 bupt/ 到北邮 GPU，从主对照开始。

~~~bash
python -m scripts.experiments.opd_evolver.attribution evaluate-primary "$RUN" --model-path "$MODEL"
~~~

主对照在同一份开发集的全部 86 道当前文字题上运行固定 Qwen，依次比较无提示、仅官方定义、同样定义加 DeepSeek 的经验；诊断者看当前题和完整历史，金标仅在生成后用于计分。经验组与基线逐题配对。开发与归纳相连的是同一种误诊，新学生、新当前题。基线把真实回忆判成步骤的子集，给出直接可修几题、实际改对几题；基线步骤类命中单列损失，其余题另报得失。无效预测留在四类混淆矩阵的失败列。只允许预先指定的 bupt_24 进入独立确认，要求相对无提示组回忆类净改善、步骤类不净退化、直接目标纠正且 Macro-F1 提高；相对定义组也须多修目标错、步骤类不净退化、Macro-F1 提高。此筛选不等于正式效果验证。训练来源的固定前三问前缀候选打分，与新开发基线单字段自由生成的协议不同，训练集错型比例不能套用到开发集。

若需比较归纳模型与样本量，可另做全因子对照。该入口独立保存一次完整评测，会重新生成共享组的结果。

~~~bash
python -m scripts.experiments.opd_evolver.attribution qwen "$RUN" --model-path "$MODEL"
python -m scripts.experiments.opd_evolver.attribution evaluate "$RUN" --model-path "$MODEL"
~~~

归纳每例的输入、原始回答和引用写入各归纳目录。评测目录的 predictions.jsonl 和 comparison.json 给出逐题输出、分组计数、各类召回及 Macro-F1。每次试验用新目录。历史八例实验可用 freeze --source legacy 复现数据选择，旧的运行与本轮分开归档。[首轮归因核验](../../../outputs/pa_opsd/opdevolver_attribution_20261208_r5/结果.md)

2026-12-08 的完整历史修正要求重新准备输入与冻结方案。旧三条历史的预测和经验分数不得混用。训练前核对学生和教师分词后仍含完整案例；输入加生成预算超出上下文时明确报错。旧案例全文对照会同时拼接两个学生的完整历史，超出模型窗口时需使用支持对应长度的模型并重新对齐全部组。

## 按训练错例选择是否采用经验

在仓库根目录使用 NumPy、SciPy、scikit-learn 1.9.1 和 joblib。每次命令使用尚未存在的输出目录。残差训练读取固定的 420 条、训练池内另 140 条、开发 140 条、严格在先学情卡及 420 条训练折清单。历史来自原 199 条作答，严格过滤同一时刻。十项统计做对数变换（正确率除外）并加入七项历史特征，结合字符 TF-IDF 拟合类别平衡的逻辑回归。各轮浅树学习金标与上轮类别概率之差。基座给修正器的训练分数来自折外推断，外折选修正参数时再做内折分组。原基线采用相同数据拟合。560 组沿用 420 折内选出的配置重新拟合。两种拟合规模不可混作单变量比较。

~~~powershell
python -m scripts.experiments.opd_evolver.residual outputs/pa_opsd/my_residual_run --log-card
python -m scripts.experiments.opd_evolver.shortlist outputs/pa_opsd/my_residual_run outputs/pa_opsd/my_shortlist_run
~~~

第二个入口复用原 Qwen 的定义与经验回答，以及同一裸基座固定前三问前缀后的四类分数。只取前两名，由 560 组选择器给候选排序。迁移补充对照在选择器四类首选为迁移时允许分类器给出该标签。各组输出锁定文件、逐题候选、选择结果、支持数、召回与混淆矩阵。86 条才有配对经验回答，140 条全量只报可覆盖的方法。当前为 CPU 诊断单项离线复核，代码不会更新 Qwen 权重。[逐组收益与协议差异](../../../outputs/pa_opsd/opdevolver_shortlist_20261208_r2/结果.md)

## 完整历史下的诊断慢循环

本轮检验同一个冻结教师获得诊断经验后，能否通过学生自身前缀上的蒸馏改善单个学生。固定来源为 24 对北邮归纳案例，规则与来源使用冻结摘要核对。划分排除来源和整份开发集的学生、题号、题干及历史指纹，教师筛选 24 题（四类各 6），正式更新 66 题，开发复测 86 道文字题。66 条包含回忆 11、概念 15、步骤 37、迁移 3。此前 86 题参与过经验分析，所以只报告开发验证。560 题选择器不进入本轮，教师额外得到的是锁定规则与明确标注的严格在先历史事实。

本地冻结入口与包内训练、评测命令如下。两次运行使用不同目录。北邮队列从解包后的 payload 根目录启动，逐一校验数据和源码，复用共享基座和环境，固定 PYTHONHASHSEED=0。

~~~powershell
python -m scripts.experiments.opd_evolver.slow_cycle_data NEW_RUN/data --tokenizer .codex_tmp/opd_qwen_teacher_tokenizer
~~~

~~~bash
bash run_slow_cycle.sh attempt_01
# 已完成训练、官方评测中断时复用已校验的整组生成
bash run_slow_cycle.sh attempt_01 resume-official
~~~

训练入口为 python -m scripts.experiments.action_distillation.v3 slow-diagnosis。使用完整 199 项历史，公开前缀由当前学生生成最多 8 个 token。保留实际证据前缀并核对题号。关闭学生 LoRA 的固定教师看到同一前缀。两组共同看到相同的严格在先同标签统计和参考诊断，B 额外看到规则。四个英文标签的首个区分 token 用作诊断动作，优化单决策位的 KL(T||S)，无额外金标交叉熵、话术或格式损失。最后四层注意力的 q/k/v/o 投影使用 LoRA，rank 8、alpha 16、dropout 0，学习率 1e-5、累积 2 条、单轮 33 步。短批和正式训练每组均从同一裸基座与 LoRA 初始化开始。

先用最长两条更新样本分别做一次真实短批更新，核验梯度、权重差、教师不变及共同起点。24 条教师筛选在同一学生前缀上比较四种输入。盲判时 B 须提高回忆召回和 Macro-F1，正确数和步骤召回不能减少；给参考诊断时，B 的金标负对数似然还须下降。筛选失败只保存工程短批和筛选结果；通过则先让短批适配器运行两题官方生成到诊断计分。至少一个输出可解析才继续正式训练。

正式输出含两组适配器、逐题前缀/分数/梯度、基座和两组学生的无检索受限选择结果，以及固定 LongTutor ba40af3 的完整回复、原文和所有失败项。slow_cycle_score 输出四类离线诊断、召回、混淆矩阵及逐题配对。正式评测分母 86，教学内容分另计。两组底稿、官方提示摘要、部署包及本地测试见[开机前审计](../../../outputs/pa_opsd/opdevolver_slow_20261208_r2/开机前审计.md)。

## 诊断金标与历史引证的学生对照

本节记录 R3 的历史三组方案。当前 GPU 入口见下方双组对照。

固定 560 题训练和 140 题开发，保留原始 199 条历史及含图片标记的题，模型接收数据集提供的文本。该实验检验诊断监督，不继承上一轮筛选失败的经验。三组从同一个 Qwen2.5-7B-Instruct 和同一份新 LoRA 出发，各训练一轮。学生先根据公开输入采样最多 8 个证据 token，三个损失都计算在随后的同一个英文诊断决策位置。

| 组 | 训练信号 |
| --- | --- |
| CE | 对四个诊断动作直接计算训练金标交叉熵 |
| Gold | 固定教师另见该训练题的诊断金标，蒸馏其在学生当前前缀上的四类分布 |
| Gold + Evidence | 教师再见标注理由引用的、属于同一学生且严格早于当前题的原始记录 |

仅抽取方括号题号；显式连接的短连续区间最多展开 10 个题号间隔。普通圆括号可包含算式、日期、数值，忽略。排除与当前题号相同的引用。教师得到可逐字核验的题目、时间、知识点和正误，不拼接标注者对心理状态的推测。找不到可用记录时，两个教师提示逐字一致。三组使用相同样本顺序、逐题随机种子和学习率，累积 2 题更新一次，各 280 步。各学生更新后的采样前缀允许随策略变化。

本地冻结时使用与基座摘要一致的 tokenizer 目录，并在启动 Python 之前设置环境变量 `PYTHONHASHSEED=0`。冻结入口为 `python -m scripts.experiments.opd_evolver.diagnosis_privilege_data NEW_RUN/data --tokenizer TOKENIZER_DIR`。GPU 入口在部署包根目录运行。

~~~bash
export PRIVILEGE_MODEL=/path/to/verified/Qwen2.5-7B-Instruct
export PRIVILEGE_PYTHON=/path/to/venv/bin/python
bash run_diagnosis_privilege.sh attempt_01 start
# 已完成三组训练，评测中断后复用完成且哈希一致的整组生成
bash run_diagnosis_privilege.sh attempt_01 resume-eval
~~~

启动脚本先校验部署包、基座和环境，随后由 `v3 diagnosis-privilege train` 在长样本上逐组做真实短批，记录直接梯度、LoRA 权重变化、固定教师核验和步数，并让一个短批适配器完成两题官方自由生成。通过后进入正式训练。`v3 diagnosis-privilege evaluate` 对同一开发集运行裸基座和三组学生，核对逐题官方提示与适配器哈希，固定贪心生成和 3000 token 预算。输出含每组步骤、LoRA、回执、官方自由回复及失败、四类支持数、召回、混淆矩阵、Macro-F1 和逐题翻转。汇总称为“诊断单项离线复核”。[开机前审计与部署包](../../../outputs/pa_opsd/diagnosis_privilege_20261208_r3/开机前审计.md)
## 教师信号的零更新复核

从与固定训练集重合的 420 条历史基座缓存中，选取三个记忆答案已成功解析的 32 题，沿用冻结训练顺序；四类各 6 题有引证、2 题无引证。完整清单预先锁定。输入为固定 R3 的学生历史、引证、Qwen 分词器和经 SHA 核验的官方训练缓存。分别在 R3 诊断短前缀、官方提示及重建的基座记忆回答前缀上进行对照。每种协议内四组共用同一个前缀。列为公开输入、金标、金标加同学生其他历史、金标加引用历史。两种历史组匹配数量，逐条尽量匹配分词长度，使用相同提示包装。

~~~bash
# 部署包根目录；MODEL 指向已核验的 Qwen2.5-7B-Instruct 快照
sha256sum -c payload.sha256
python -m scripts.experiments.opd_evolver.privilege_method_probe probe data "$MODEL" attempt_01
~~~

从仓库重新准备数据时运行 `python -m scripts.experiments.opd_evolver.privilege_method_probe prepare NEW_RUN/data TOKENIZER_DIR`。最终以一对一分配同时匹配时间和长度，保留未满足容差的样本，并单列所有配对均满足容差的题。输出 paired.jsonl 保留每道题两种协议、前缀 token、逐条时间和长度差、四个首 token 的词表总质量、四类条件分布和各完整标签对数概率。summary.json 按协议、引证覆盖、匹配情况和类别分层。仅教师前向，无优化器和权重更新。[方法复审与最终包](../../../outputs/pa_opsd/privilege_method_audit_20261208_r3/审计结论.md)

## 直接金标和金标教师的双组对照

两组各用同一份 Qwen2.5-7B-Instruct 快照和相同初始化的 LoRA、固定 560 道训练题顺序、每题同样的种子规则（42 加行位置）、学习率 1e-5、样本累积 2，正式训练各更新 280 步。学生每次看到当前题和完整 199 条公开历史，先从自己的当前模型采样至多 8 个证据 token。CE 在紧随其后的诊断位置把四类中的人工标签作为硬目标。OPSD 给冻结教师同题的额外诊断金标，让它为该学生刚生成的同一前缀打分，最小化教师到学生的四类 KL。诊断损失使用四个英文标签首 token 归一化后的分布。两组的前缀可在学生更新后自然分化。

从部署包根目录执行，`PRIVILEGE_MODEL` 指向冻结基座，`PRIVILEGE_PYTHON` 指向可运行 BF16 的 Python 环境。第一次开机执行 `smoke`，新包省略模式时也只执行短批。历史三组复现需显式传 `start`。

~~~bash
bash run_diagnosis_privilege.sh attempt_smoke_01 smoke
# 短批回传核验后，另启正式运行
bash run_diagnosis_privilege.sh attempt_full_01 two-arm
# 正式训练完成而评测中断时，验证已完成的预测和适配器哈希后续跑
bash run_diagnosis_privilege.sh attempt_full_01 resume-eval
~~~

短批选金标教师输入最长的两道训练题，两组各真实更新 1 步，记录诊断梯度、学生权重和有效 LoRA 变化、固定教师前后核验。重载各自适配器后，同两道开发题走官方提示、自由生成、解析和计分，状态记录两组可解析诊断数，之后退出。正式运行也预检相同路径；若任一组两个输出均无法解析，保留失败并停止。正式评估使用固定 140 道开发题，学生只读官方公开提示，从三道记忆题到诊断及教学反馈完整生成。官方脚本处理重试与失败，诊断单项离线复核以四类 Macro-F1 为主，保留 140 分母、类别支持、召回、混淆矩阵、失败和同题翻转。输入与预测见每次运行目录，封存集继续冻结。[开机前审计与部署包](../../../outputs/pa_opsd/gold_ce_vs_opsd_20261208_r1/开机前审计.md)
