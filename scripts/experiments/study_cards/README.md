# 同题异生的学情卡试验


2026-12-14，双历史反馈。[单旧题训练](cf_intro.py) · [支持词元加权](cf_credit.py) · [单历史确认](cf_intro_check.py) · [双旧题顺序检查](cf_two_history.py) · [双旧题训练](cf_choice.py) · [首次分歧权重](cf_first.py) · [固定第三位](cf_third.py) · [旧适配器回放](cf_choice_prior.py) · [引文提示](cf_quote_prompt.py) · [断句复核](cf_finish_quote.py) · [开发集整段反馈](cf_lt_choice.py) · [R2 运行与复算](../../../outputs/pa_opsd/cf_policy_20261214_r2/README.md) · [R3 数据、命令与状态](../../../outputs/pa_opsd/cf_choice_20261214_r3/README.md) · [结果](../../../outputs/pa_opsd/cf_choice_20261214_r3/结果.md)。
2026-12-14，反事实 OPD。用 [cf_examples.py](cf_examples.py) 构造 188 条正误示范，[cf_public.py](cf_public.py) 固定选题与推理输入，[cf_train.py](cf_train.py) 训练在线、等权、固定和 SFT，[cf_loss.py](cf_loss.py) 计算蒸馏权重。[cf_train_v2.py](cf_train_v2.py) 与 [cf_replay.py](cf_replay.py) 做混合回放。[条件变化](cf_transfer.py) · [标点对照](cf_probe.py) · [遮挡选稿](cf_rescore.py) · [运行、输入输出及复查命令](../../../outputs/pa_opsd/cf_bridge_20261214_r1/README.md) · [实测](../../../outputs/pa_opsd/cf_bridge_20261214_r1/结果.md)。

2026-12-14，固定当前错题更换旧题与草稿。[训练](relation_opd.py) · [固定写作器](relation_write.py) · [冻结教师及公开特征](relation_cache.py) · [新题迁移](relation_external.py) · [命令与输入](../../../outputs/pa_opsd/relation_opd_20261214_r1/README.md) · [结果](../../../outputs/pa_opsd/relation_opd_20261214_r1/结果.md)。

2026-12-13，跨题证据选择与反馈复核。训练入口 [evidence_policy.py](evidence_policy.py)，对照 [evidence_controls.py](evidence_controls.py)，固定写作模型 [evidence_write.py](evidence_write.py)，交叉情境 [evidence_transfer.py](evidence_transfer.py)。[输入、命令、审计与评分协议](../../../outputs/pa_opsd/evidence_plan_20261213_r1/README.md) · [配对分析](../../../outputs/pa_opsd/evidence_plan_20261213_r1/结果.md)。

从仓库根目录依次运行以下命令。将 RUN 换成新的归档目录。冻结的样本限训练池中题 1121 和 1120。

```
python -m scripts.experiments.study_cards.pilot prepare RUN
python -m scripts.experiments.study_cards.readout RUN
python -m scripts.experiments.study_cards.pilot reveal RUN
```

输入为固定 split_manifest.json、gold_inputs.jsonl 和训练集参考标签。prepare 仅使用训练 ID、当前题和严格在先的历史，写出 cards.json 与 lock.json。readout 按题型挑选最多三条可追溯记录，生成中文学情卡和弱线索文件。reveal 核验摘要后才读取金标，不生成强制四分类预测。

四种严格模式与全部结果见[首次训练池检查](../../../outputs/pa_opsd/study_cards/pilot_20261207_r2/结果.md)。当前为手工审核小型题号目录的覆盖检查；未进入官方开发评测、GPU 推理或学情卡 SFT。

## 从完整历史计算学情卡特征

`python -m scripts.experiments.study_cards.trajectory RUN` 在本地 CPU 运行。需要与历史题干分类器兼容的 scikit-learn。输入为冻结的 420、stage2 及开发清单，官方公开的作答日志和旧分类器的逐题预测。先验证文件摘要与逐题提示。560 条按连通组做五折，另用 420 条拟合后评固定开发 140 条。每折独立拟合字符 TF-IDF、标准化和类别平衡逻辑回归。

七项新增量仅由当前时间之前、共享知识点且已知正误的作答计算。两种对照口径分别保留或剔除与当前题同刻的记录来生成十项原统计。cards.jsonl 保存输入、记录引用及可读摘要，predictions.jsonl 保存各组四分类预测，summary.json 含混淆矩阵、类别命中、配对区间和排重检查。[开发与五折结果及逐题变化](../../../outputs/pa_opsd/study_cards/trajectory_20261208_r3/结果.md)。本次验证范围为分类器诊断。

## 冻结基座有卡与无卡的官方开发集对照

入口为 `frozen_base.py`。两组固定 Qwen2.5-7B-Instruct 的 a09a354 快照，使用原版 LongTutor 三个记忆问题及全部 199 条历史。有卡组增加同一学生严格在先、至少共享一个知识点且有正误的作答次数、答对数及比例、距最近答对时间、最近连续正误次数。同刻异序影响连续次数时标为无法确定。本轮没有经验证的前置知识点图谱。固定开发集曾用于前期实验，结论限开发集。

在本地仓库根目录设置 `$env:PYTHONHASHSEED='0'`，将 RUN、TOKENIZER 换成实际路径。每条命令使用独立进程。仅 prepare 读取本地金标文件以提取官方公开问题和核对缓存。模型收到的问题文件仅含 ID 和三条问题文字。有卡组开机前准备情况见[审计回执](../../../outputs/pa_opsd/study_cards/base_card_dev140_20261210_r3/开机前审计.md)。

```text
python -m scripts.experiments.study_cards.frozen_base prepare --packet RUN/packet --tokenizer TOKENIZER
python -m scripts.experiments.study_cards.frozen_base score --packet RUN/packet --generation RUN/generated_2 --out RUN/score_2 --count 2
python -m scripts.experiments.study_cards.frozen_base score --packet RUN/packet --generation RUN/generated_140 --out RUN/score_140 --count 140
```

在北邮新运行目录校验部署包 SHA-256 并解包。先执行第一条，回传 generated_2 并走通本地官方评分，再执行第二条。输出按规模隔离，中断使用原参数续跑。GPU 只生成有卡组 2+140 题，官方格式重试另计。无卡 140 条复用旧预测。评分在本机通过北邮网关完成。

```bash
bash scripts/experiments/study_cards/run_frozen_base.sh 2
bash scripts/experiments/study_cards/run_frozen_base.sh 140
```

正式评分见 score_140/official_summary.json。paired.jsonl 按同一学生和当前题对齐两组官方判分。paired_confusions.json 含各类及空预测计数，可读取回忆失败与步骤错误两个误判方向。无卡缓存来自另一台 GPU，模型、逐题提示、推理协议和裁判已核对。旧 Content 获评 134/140，本轮主问题是诊断。

## 历史分类器与 Content OPSD

从仓库根目录运行，每次使用新的输出目录。分类器读固定 Gold 训练池、独立开发提示、Silver 审查队列和 XES 作答，候选为类别平衡逻辑回归与浅层梯度提升树。五折按学生、当前题号、题干和历史指纹连通组划分。选参指标为训练池折外四类 Macro-F1。为 Content 训练产生的每条诊断使用嵌套交叉验证，内部重新选参。开发诊断单项离线复核保留全部 140 题。分类器训练包需要 NumPy、SciPy、scikit-learn、joblib 和 threadpoolctl。

```bash
python -m scripts.experiments.study_cards.classifier_content RUN
python -m scripts.experiments.study_cards.content_opsd prepare RUN RUN/content_packet
python -m scripts.experiments.study_cards.content_opsd train --mode cpu-check --packet RUN/content_packet --model QWEN_TOKENIZER_DIR --out RUN/content_cpu
```

部署用 `classifier_content.predict_public(directory, row)` 读取分类器和难度快照，输入为包含官方消息的公开记录，返回诊断和学情卡。当前月以前的作答用于估难，学情卡筛选严格早于当前作答的个人历史。题型和变式采用题干格式与关键词近似。每条 Silver 的初始权重为 0 或 0.4，随后按每类的加权总量进行平衡。

`content_opsd.messages` 用当前题、分类器预测、映射策略和可追溯学情卡构造生成输入，生成的整段文字对应官方 `content`。训练教师额外读取标准解，若训练金标与折外预测一致，再读同策略参考反馈。学生自己采样反馈，固定教师与学生在同一续写的全部有效位置计算逐 token JSD，每题取均值，再按尝试题数归约。训练产物保存逐题 token、梯度和 LoRA。CPU 检查使用随机初始化的小型 Qwen2。7B 的 `--mode short` 和 `--mode formal` 另需 `--pin` 指向受核验的基座回执目录，分别使用四题和全训练池。实验状态和评分口径见[本轮结果](../../../outputs/pa_opsd/classifier_content_20261211_r2/结果.md)。

## 同刻边界和迁移诊断复核

在仓库根目录执行以下命令，RUN 为新的空闲路径。输入为固定 560 条 Gold 训练样本、140 条开发提示与独立参考、XES 原始问题级日志、锁版 LongTutor 连续序列和两份旧分类器预测。均使用本地 CPU。

```bash
python -m scripts.experiments.study_cards.time_boundary RUN
python -m scripts.experiments.study_cards.transfer_readout RUN
python -m scripts.experiments.study_cards.refill_history RUN/refill RUN
python -m scripts.experiments.study_cards.transfer_candidate RUN/format_candidate RUN
```

第一步核验题号、正误、毫秒和原序列位置，复现旧分类器并按训练折选择逻辑回归。第二步只对开发集中 14 个迁移金标做事后归因。第三步从原日志重取开始时间严格在先的最近至多 199 项。第四步在官方原窗口与删同刻窗口搜索题型特征和迁移偏置。复用第四步模型时，用同目录 selection.json 的 width_c_transfer_offset 第三项调用 transfer_candidate.predict，确保执行加偏置后的读出。诊断结果按完整开发分母离线计四类 Macro-F1、各类召回和混淆矩阵。逐题证据在 transfer_evidence.jsonl，模型、分组、预测、配对区间及重取位置分别随运行归档。[实测结果与限制](../../../outputs/pa_opsd/time_boundary_transfer_20261211_r2/结果.md)

## 官方历史中的问法配对

```bash
python -m scripts.experiments.study_cards.question_pairs RUN
python -m scripts.experiments.study_cards.pair_recall RUN RUN/half_recall
```

本地 CPU。第一步读取固定 420 条 Gold、140 条开发提示和官方历史，复现旧分类器，比较三个配对特征组，在训练五折内选特征及偏置，保存权重、折外边际、开发逐题先例、混淆矩阵和配对区间。第二步从两组训练正例的折外边际选择达到一半迁移召回的阈值，复用上一步权重，以完整开发集比较同一训练召回目标的误报代价。RUN 应为新路径。[结果和证据](../../../outputs/pa_opsd/question_pairs_20261211_r2/结果.md)


## 官方前缀分类器与多种 Content OPD

`python -m scripts.experiments.study_cards.router_packet RUN/packet` 复算 420 题训练池的分组折外预测，在每个外折内重新选择规则和浅树。随后用冻结的 111/140 分类器重算 stage 140 和开发 140 条，按 ID 和预测校验旧档。训练共 560 条，个人学情卡仅引用严格在先的可见记录。诊断使用官方原序列前缀。训练侧按题号读取经题干和解析核对的数学首步，额外示例取自已审阅的 Gold 短句，按题号和预测策略匹配。开发包只含公开输入。输入清单、哈希、折内划分与随机种子见运行归档。

北邮从仓库根目录运行。PACKET 为已核验训练包，MODEL 为固定 Qwen2.5-7B-Instruct 快照，PIN 包含 base_verification.json，RUN 为新的运行目录。每次启动传入一个阶段和独立输出目录。

```bash
python -m scripts.experiments.study_cards.content_compare launch --packet "$PACKET" --model "$MODEL" --pin "$PIN" --phase probe --out "$RUN/probe" --devices 0
python -m scripts.experiments.study_cards.content_compare launch --packet "$PACKET" --model "$MODEL" --pin "$PIN" --phase short --out "$RUN/short" --devices 0
python -m scripts.experiments.study_cards.content_compare launch --packet "$PACKET" --model "$MODEL" --pin "$PIN" --phase pilot --out "$RUN/pilot" --devices 0
```

probe 在四道训练题上比较三种教师输入下“引导下一步”和“直接报答案”两个候选的平均对数概率，更新量为零。short 对四种训练配置各做四题一步真实更新并生成四道开发题，同时生成冻结基座对照。pilot 各从同一基座新建 LoRA，24 题六步，开发 32 题。extended 用 96 题 24 步、开发 140 题，分批四题生成。formal 可用 560 题 140 步和开发 140 题。四种训练配置分别采用 JSD、教师到学生的 KL、学生到教师的 KL，以及 JSD 加经过核对的参考短句。前面三组只给教师解法首步。所有方法只监督学生自行采样的反馈正文，按题内有效 token 平均再按批内尝试题数归约。教师为禁用 LoRA 的冻结基座。每种方法的起点、学生输入、种子、题序、生成上限和更新预算相同。两卡可传 `--devices 0,1`，每个设备独占一个串行队列。失败运行保留，重试使用新目录。

每组保存 config、rollouts、steps、adapter、receipt 及开发集生成原文。配对导出保存 blind.jsonl、key.jsonl、summary.json。回传后可运行 `python -m scripts.experiments.study_cards.content_readout PACKET RUN/阶段 DEV_REFERENCES NEW_OUTPUT --phase 阶段`。参考文本重合度、引用、长度和空回答计数用于离线排查，保留全部题目。API 调用数为零。Content 语义评分按当轮授权执行。[本轮 CPU 审计与运行清单](../../../outputs/pa_opsd/router_content_opd_20261212_r2/)

部署时用 `python -m scripts.experiments.study_cards.public_router PUBLIC_INPUT.jsonl NEW_OUTPUT.jsonl`，或一次加载 PublicRouter 并逐条 predict。它只读取前两个公开消息和样本 ID，输出分类器诊断及学生模型上线时可用的反馈提示。固定开发集 140 个诊断和实际提示逐条重算一致，空历史返回概念缺口。[上线接口复核](../../../outputs/pa_opsd/router_content_opd_20261212_r2/deployment_verify.json)

分类器的 joblib 权重由 scikit-learn 1.9.1 保存。用对应版本的 Python 环境加载。在本机仓库根目录的 PowerShell 中可复用当时的依赖目录，再运行上述部署命令。

```powershell
$env:PYTHONPATH = "$(Resolve-Path .codex_tmp/diagnosis_probe_deps);$env:PYTHONPATH"
python -c "import sklearn; print(sklearn.__version__)"
```

教师特权核对可在同一训练包上单独运行。以下第一条从 560 个训练情境锁定 32 个不同题号，每种预测诊断八题。第二条在固定 7B 上做零更新前向。同一题在三种条件下依次读取公开输入、本题数学首步、同诊断另一题的数学首步。三者均只在相同 Gold 回复开头最多 48 个 token 上计算平均对数概率。提示不含 Gold 反馈，每个 token 的评分均以此前的 Gold token 为条件。匿名学生反馈质量另由公开输入生成的回复核对。

```bash
python -m scripts.experiments.study_cards.privilege_probe prepare "$PACKET" outputs/pa_opsd/gold_evidence_first/inputs_v1 "$RUN/plan"
python -m scripts.experiments.study_cards.privilege_probe run "$PACKET" "$RUN/plan" "$MODEL" "$PIN" "$RUN/probe"
```

### 教师能否把学生做对过的题用于下一步引导

2026-12-13，`history_teacher.py` 已在北邮 4090 D 完成固定 7B 的零更新验证。使用上次训练包的 560 条训练输入，按 `data/pa_opsd/content_history_links.tsv` 零基行号选 20 个可类比样本和 4 个空卡样本。先比对原卡和预测，再固定五种输入。公开组与通用指令组可在推理时使用。旧教师读首步和可选示例，后两组依次追加同一通用指令、具体旧题与数学联系及教学动作。五组都用同一张公开学情卡，未测量学情卡单独贡献。

```bash
PACKET=outputs/pa_opsd/router_content_opd_20261212_r2/packet
python -m scripts.experiments.study_cards.history_teacher prepare "$PACKET" outputs/pa_opsd/gold_evidence_first/inputs_v1 data/pa_opsd/content_history_links.tsv "$RUN/plan"
python -m scripts.experiments.study_cards.history_teacher run "$RUN/plan" "$MODEL" "$PIN" "$RUN/result"
python -m scripts.experiments.study_cards.history_teacher blind "$RUN/plan" "$RUN/result" "$RUN/blind"
```

使用新目录。第二条命令先跑两题各两组短批，再生成正式回复。逐题 token 保存在 `result/responses.jsonl`。核对 `blind/anonymous.jsonl` 时只看公开题面和匿名输出，记录判断后再读 `mapping.jsonl`。主比较是同指令时添加整份人工备注的效果。用对旧题、数学联系成立、给出下一步且没有实质错误、臆测旧解或直接报答案才通过。空卡另报。该检查没有调用 LongTutor 语义裁判。[本次记录及更正批次](../../../outputs/pa_opsd/history_teacher_20261213_r2/结果.md)

## 2026-12-13　历史类比的在线前缀蒸馏

入口 [bridge_opd.py](bridge_opd.py)。使用 [固定的分类器输出与公开学情卡](../../../outputs/pa_opsd/router_content_opd_20261212_r2/packet/manifest.json)，不改变学生提示。准备时逐条重建 560 条训练和 140 条开发输入。训练集 24 条来自历史关联试验，另取 8 条无成功先例和 96 条有候选记录的情境。后者经 [逐条复核](../../../data/pa_opsd/bridge_review.tsv)，只有给出联系的 58 条允许教师引导回忆。“-”表示不强制类比。该表由 Codex 根据训练卡人工整理，行号从 0 计。加上之前的 20 条类比，128 条里 78 条有联系，50 条直接引导本题。教师同时看到训练题数学切入点。未读取开发参考回复作为监督。

本地运行下面的 Python 片段，输出目录须未占用。

```python
from pathlib import Path
from scripts.experiments.study_cards.bridge_opd import prepare
prepare(Path("outputs/pa_opsd/router_content_opd_20261212_r2/packet"),
        Path("outputs/pa_opsd/gold_evidence_first/inputs_v1"),
        Path("data/pa_opsd/content_history_links.tsv"),
        Path("data/pa_opsd/bridge_review.tsv"), Path("RUN/panel"))
```

北邮目录准备 packet、panel、pin/base_verification.json 和代码。MODEL 指向核验后的 Qwen2.5-7B-Instruct。首次运行加 --smoke，4 样本真实更新后生成开发集前 4 条，并在本机核对。正式命令如下。

```bash
python -m scripts.experiments.study_cards.bridge_opd --packet packet --panel panel --pin pin --model "$MODEL" --out online --method online
python -m scripts.experiments.study_cards.bridge_opd --packet packet --panel panel --pin pin --model "$MODEL" --out fixed --method fixed
python -m scripts.experiments.study_cards.bridge_opd --packet packet --panel panel --pin pin --model "$MODEL" --out repeat --method online --seed 314
```

online 用更新中的学生采样，fixed 关闭适配器采样，每步都重采。学生和固定教师在同一条公开回复前缀上分别使用公开输入和带备课说明的输入。逐样本前 64 个生成位置含首次 EOS，前 8 个权重 3，其余 1，按权重和归一再除以批量 4。只最小化教师到学生的全词表 KL。reverse 分支切换方向。训练采样温度 0.8、top_p 0.95，LoRA 初始化固定 42，学习率 5e-5。每步保存 rollouts.jsonl、steps.jsonl，最终保存 adapter、receipt.json 和 generate/responses.jsonl。学生部署与冻结对照均为公开输入、贪心、批量 4、最多 192 token。

[正式归档](../../../outputs/pa_opsd/bridge_opd_20261213_r3/) 的 verify.py 核对生成和训练 token，summary.py 无参复算诊断，指定全部已评分组名则按题号配对自举复算 Content。grade.py 只封装固定 LongTutor 上游 Content 函数与北邮网关，运行前须另行取得本轮授权。裁判只看到参考和候选，不会独立核验旧题是否真实。各目录包含输入与失败记录，复跑应新建目录。

### 2026-12-14　双旧题、备课算式与教学反馈

- 同人换题换序使用 cf_switch.py、cf_readout.py、cf_confirm.py，分别见 [77 人](../../../outputs/pa_opsd/cf_switch_20261214_r4/README.md) 与 [131 人复验](../../../outputs/pa_opsd/cf_confirm_20261214_r9/README.md)。观察自由生成与强制引用前缀的差异。
- 两行算式从 cf_math_clean.py 进入 cf_math.py。cf_regret.py 计算草稿分歧，cf_arithmetic.py 与 cf_execute.py 用算式执行结果修正候选。公开输入与回传后评分见 [数学主试验](../../../outputs/pa_opsd/cf_math_20261214_r5/README.md)。cf_role_read.py 用于 [改条件](../../../outputs/pa_opsd/cf_roles_20261214_r7/README.md)，cf_svamp.py 用于 [英文双题](../../../outputs/pa_opsd/cf_svamp_20261214_r8/README.md)。
- 自然教学用 cf_feedback.py 复用 cf_train.py 的示范和 cf_public.py 的公开提示，按 [独立的 188 条训练协议](../../../outputs/pa_opsd/cf_feedback_20261214_r6/README.md) 执行。算式模型没有接入这一轮教学。
