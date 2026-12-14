# 教学动作级蒸馏与三轮技能验证

## 裸基座诊断监督 A/B

此训练入口使用 Python 3.11 或更新版本，并需要 PyTorch、Transformers、PEFT、SciPy 和 Safetensors。

固定 Qwen2.5-7B-Instruct 基座、初始 LoRA、固定教师、训练样本及顺序。A 使用 `--arm pa`，B 使用 `--arm pa_gold_diag`，两组共用 `--material records --start-from-base`。A 优化动作 KL、话术 JSD 和格式损失。B 另在学生的诊断位置增加权重 1 的四分类金标交叉熵。正式训练为 72 条、36 次更新、种子 20261127。

```bash
python -m scripts.experiments.action_distillation.v3 --bundle "$BUNDLE" --model "$MODEL" --out "$RUN/A" --start-from-base --teacher-mode fixed --material records --arm pa
python -m scripts.experiments.action_distillation.v3 --bundle "$BUNDLE" --model "$MODEL" --out "$RUN/B" --start-from-base --teacher-mode fixed --material records --arm pa_gold_diag
```

`BUNDLE` 指向按下文准备的裸基座输入包，`MODEL` 指向回执核验的权重目录，`RUN` 是已创建的实验目录。各组回执包含起点、教师模式、材料和最终权重哈希。准备和训练需要本地数据及模型。

LongTutor 正式对照使用上游提交 `ba40af3b9e976f5960c42a15a645c0e9c3a7d718` 的 `eval_ai_tutor.py` 与 `compute_ai_tutor_eval_metrics.py`。A/B 用同一批开发集 140 条、相同生成参数及同一 `deepseek-flash` 裁判。生成时服务加载各组 LoRA，温度 0，输出上限 3,000 token。训练内结构化生成由 `evaluate.py` 提供，仅用于排查。

新运行的 GPU 实例、共享存储、SSH/SCP 和账单收尾按 [北邮平台接入指南](../../../docs/北邮普惠算力平台接入指南.md) 执行。下文的 AutoDL 目录和自动关机参数用于对应历史运行。

## Baseline 3 训练侧分类器软标签

对照为种子 20261127 的 B（`pa_gold_diag`）。新组 `pa_gold_soft_diag` 在同一学生诊断位置保留金标交叉熵，另加权重 1 的 KL（分类器概率到学生概率，温度 1）。分类器使用题干和十项历史统计，固定的 OPSD 教师仍负责动作和话术。推理使用原公开提示。

在仓库根目录运行 `python -m scripts.experiments.action_distillation.prepare_soft_targets outputs/pa_opsd/fixed_teacher_history_base_20261130_run1/bundle <新目录>/bundle`。准备器使用冻结的训练侧记录生成 72 个按 ID 排列的概率目标和协议，55 个取分组折外预测，17 个来自与分类器拟合组隔离的训练池。把原输入包的 train、dev、materials 和基座回执配入同一 bundle。正式训练、B 权重复测、四选一开发评估和本地结果见[运行目录](../../../outputs/pa_opsd/pa_diag_soft_20261201_r1/)。

`v3.py --arm pa_gold_diag --material records --start-from-base` 在已冻结的 C 组配置上增加权重为 1 的四类 Gold 诊断 CE。原 `pa` 入口可复现对照。[单项实验设计、数据与运行命令](../../../docs/PA-OPSD单项诊断监督实验设计.md)

本目录实现开题 V3 的两项研究。学生只看题面和该学生的可见历史。训练时，同源教师可收到标准解、量规、来源明确的 Eedi 误概念候选及三角色意见。研究点二另测通过独立准入的技能能否沉降进参数。正式 LongTutor 推理使用独立的原版官方入口。

## 教师看历史统计还是原始记录

直接从原始 Qwen 开始时，在准备命令末尾加 `--start-from-base`。脚本将起点锁定在固定基座，并为三个学生分别创建同一种子初始化的零输出 LoRA。教师打分时关闭学生 LoRA，使用未经本项目微调的固定基座。训练与评测分别检查起点、材料、初始 LoRA 和产出权重的哈希。此协议的 GPU 包只包含训练及评测所需文本、配置和代码。下文的 560 条 Gold SFT 起点属于另一轮实验。

11 月 30 日先导复用同一 Gold SFT 起点、冻结教师快照、72 个训练情境和 36 次更新。三组均走 `v3.py --arm pa --material ...` 的动作 KL、话术 JSD 和格式损失。历史 `--arm solution_only` 只优化话术 JSD。A 教师看标准解，B 另看十项统计，C 另看至多两条记录。统计来自与分类器相同的函数。选记录时按共享知识点和时间匹配，优先最近一条与最近一条相反正误的记录，缺少相反正误时取次近的一条。所有教师历史严格早于当前作答。学生侧沿用 V3 固定的题干与至多三条历史。两名教师都能看到的标准解片段统一限长，三组额外资料上限均为 768 token。

本地从仓库根目录运行 `python -m scripts.experiments.action_distillation.prepare_history_comparison RUN --tokenizer BASE/tokenizer.json`，在新目录中生成 GPU 包、材料审计和预先抽取的 32 题。复制 GPU 包到实例的持久存储，在空目录解压。设 `MODEL` 为固定基座目录，`TRAIN_PY`、`EVAL_PY` 为训练和 vLLM 环境的 Python 绝对路径。北邮运行用 `AUTO_POWEROFF=0 bash run_history_comparison.sh`。历史 AutoDL 运行的 `AUTO_POWEROFF=1` 在打包校验后发出五分钟关机指令。队列锁防止重复训练。六次训练结束后，以同一 vLLM 进程逐个加载适配器，各做四题生成检查和 140 题结构化生成。网络中断时结果仍在实例持久存储。异常可按队列脚本支持的方式在原运行目录恢复。新权重的 GPU 验证以实际回执登记。

下载 `results.tgz` 和 `results.sha256`，比对哈希后将结果解压到 RUN 下新建的 `returned`。本地执行 `python -m scripts.experiments.action_distillation.score_history_comparison blind RUN RUN/returned/predictions`，逐一盲读 `review/blind.jsonl`。同题相同文字只评一次，选项顺序随机。将匿名编号和评语标记写入 `review/ratings.json`，合适、可执行、数学正确、没有史实错误或泄题记 U，其余可组合 M（数学或题意错误）、H（无据历史）、L（泄题）、V（含糊、离题、空回复或无法核实）。参考解供评阅者判断数学正误。缺图题若文字不足以判定，记 V 并留理由。用同一命令把 `blind` 改为 `report` 可生成配对结果及对照表。诊断用固定 140 题的结构化四选一和 Macro-F1；教学按每种诊断八题的分层子集报告。两项均为开发阶段内部指标。

## 数据和模型

从仓库根目录运行 `python -m scripts.experiments.action_distillation.prepare NEW_RUN`。固定划分为 Gold 训练 560、开发 140、封存 300。本次只打开训练与开发参考。按现有时序检索选择最近三条入选原文，模型在这些可见位置中选依据，可选 0 表示证据不足。训练参考标签仅用于分层、Gold 对照监督或离线检验。三角色推理的消息构造只读取公开数据与已声明的特权字段。

主对照从有解析的纯文字训练题按固定散列顺序四类轮换，各取 18 道；全量扩展使用符合相同条件的全部 373 道。前者固定 72 个样本、36 次更新，后者 373 个样本、187 次更新。两种规模都从同一原 Gold SFT 适配器开始。所有相同规模的权重组共享训练行顺序与学习率。基座 Qwen2.5-7B-Instruct 固定到 `a09a35458c702b33eeacc393d103063234e8bc28`。输入、逐项哈希、模型版本、shell 脚本与实际使用的源码快照保存在[本轮输出目录](../../../outputs/pa_opsd/v3_full_20261127_run1/)。

## 训练入口

1. `train.py` 提供首轮工程对照，动作和内容均用 JSD，另含 Gold 文本 SFT、固定教师离策略分布匹配、错配及等长无关输入。此轮较早的错配算法允许重用供体，正式 V3 对照另用一次一人的最小代价匹配。
2. `eedi.py NEW_RUN data/eedi/misconceptions-graph/data/misconception-map.csv` 产出知识点到明确 construct 和 misconception ID 的对照。候选描述来自原图谱，不作为学生诊断标签。
3. `team.py --bundle NEW_RUN --model BASE --adapter GOLD --out NEW_RUN/team` 逐阶段批量运行诊断者、策略教师和审核者。另行去掉误概念输入，重新生成受影响题的三个角色。扩展训练可用 `--train-only` 跳过开发和反事实生成。
4. `v3.py --arm pa --bundle NEW_RUN --model BASE --adapter GOLD --count 72 --out NEW_RUN/v3_pa` 执行 PA-OPSD。学生按温度 0.7 生成证据、诊断、动作与话术。教师分支在学生的同一续写前缀上打分并停止梯度。动作损失为八类上的教师到学生 KL，话术损失为对称 JSD，格式锚定只对固定结构字符计算交叉熵。联合系数分别为 0.5、0.5、0.05。动作独立、内容独立、教师文本 SFT、错配、等长无关、仅标准解和去 Eedi 均有独立入口与权重。供体通过匈牙利算法按特权 token 长度匹配，禁止同题或同解。教师文本 SFT 遇审核输出不可解析时，使用冻结教师重新生成结构化目标，并留痕。

### 教师参数与官方 OPSD 的对应

以作者仓库提交 [`ae7d2519e94920c4eb6206c0c26de46d9c50abae`](https://github.com/siyan-zhao/OPSD/tree/ae7d2519e94920c4eb6206c0c26de46d9c50abae) 为参照。官方主实验在教师前向时关闭学生新增的 LoRA，以固定第 0 步策略，并在 `torch.no_grad()` 下给学生轨迹打分。PA-OPSD 从已训练的 Gold SFT LoRA 起跑。为保留第 0 步 Gold SFT 策略，`v3.py` 在公共冻结基座上载入一份冻结的初始适配器。`--teacher-mode` 只接受 `fixed`，也可省略。学生采样与反传均使用学生适配器，输出只保存学生适配器。`receipt.json` 记录教师模式、教师适配器哈希和上游参照提交。

11 月 27 日的 72 与 373 题 PA-OPSD 权重及技能循环采用共享适配器的动态教师，源码与配置保存在[原实验归档](../../../outputs/pa_opsd/v3_full_20261127_run1/weights_and_training.tgz)，仅用于复现对应历史结果。固定教师版本的完整 GPU 训练和 LongTutor 评测待跑。教师文本 SFT 始终使用固定来源。V3 的动作 KL、话术 JSD、格式锚定和受限生成属于本项目的变体。官方原版示例使用 token 级前向 KL（`--beta 0`）和 `--fixed_teacher`。

## 技能快慢循环

`cycles.py freeze --bundle NEW_RUN --prior PRIOR_DEV_STRATA` 在看本轮结果前锁定三轮来源、准入、更新、确认四池。各池之间禁止学生、题号和规范化题干交叉，确认池还排除上次 23 道确认题。准入池取自原始 Gold SFT 曾经见过的训练划分，当前轮次只对抽取来源独立。使用 `cycles.py execute --bundle NEW_RUN --model BASE --out NEW_RUN/cycles`，入口会核验联合模型 `v3_pa` 的固定教师回执和权重哈希。每轮固定本轮开始时的教师适配器，并在该轮的 `result.json` 中记录对应哈希。

提炼从六种教学话术模板中选择，记录触发条件、来源例及反例。准入比较现有技能库与加入候选后的技能库，使用独立 Gold 诊断、动作相容性和明确报答案标记。通过后进入记忆。未通过候选也可生成标记为 shadow 的实验性权重，仅用于量化风险，不得继承。确认时比较同一批学生在关闭检索后的联合命中、诊断 Macro-F1、显式报答案和推理开销；学生聚类重抽样求 95% 区间。额外检索增益不到 5 个百分点时，不计算保持率。明确报答案标记是文本模式，只衡量安全性的一个侧面。三个确认池均缺少迁移不足类，单轮数据不足以外推全部诊断类型。

## 开发与外部评测

- `evaluate.py` 在固定的 140 道上保存各权重的完整结构化输出。诊断正确、动作与 Gold 策略相容、二者同时命中为工程指标。公开端不读取标准解、教师意见或技能卡。结构化诊断使用多次前向，不能当作单次官方 API 调用的成本。
- `official.py` 直接调用指定 LongTutor 版本的 `eval_ai_tutor.py`。每个模型先小批再全量，保留格式失败。活跃服务模型映射、适配器实际权重、输入与预测一并核验。`judge.py` 在本地调用相同上游的 `compute_ai_tutor_eval_metrics.py`。DeepSeek 六个主组共用 5 元总额，各组记录逐请求用量及不可挪用的初始份额。全量扩展仅在主组全部结清后使用余额。
- `external_benchmark.py` 直接使用 MathTutorBench 提交 `6faed173ec2bef55cb899b2a3e0f93982f9cb176` 的题目构造、提示、解析与计分。StepVerify 和 GSM8K 的正式数据传输改为按哈希读取本地副本。四项任务为普通与困难教学提问、错步定位及苏格拉底式提问。GPU 批量生成后将完全匹配的请求与答案送回上游主入口。前两项的官方指标仅检验提问表达，不能独立证明数学内容正确。
- `analyze.py NEW_RUN` 汇总逐题结果、原始计量、技能轮次，并按当前题号整簇重抽样做配对区间。官方汇总及分母保留在 `official_dk/*.judge.log`；未完成的评分单列。

## 历史干预与报告复算

`history_probe.py --bundle RUN --model BASE --sft GOLD --out RUN/history_probe` 在 GPU 读取四组冻结权重的诊断和八动作概率。预测前在输出目录放入本轮的 `design.json`。固定前缀使用原 Gold SFT 在真实输入上生成的证据序号与诊断。自由前缀在真实、干预两种视图分别重新选择。仅翻转展示历史中的正误标记，当前题完整保留；这个干预没有教学金标。自然同题异生对照使用真实历史与已有标签，按当前题等权。复现实测环境、版本、命令和逐项结果见[干预归档](../../../outputs/pa_opsd/v3_full_20261127_run1/history_mechanism.tgz)。

从仓库根目录以 `python -m scripts.experiments.action_distillation.<模块名>` 调用：`analyze RUN` 和 `analyze RUN/scale` 读取对应逐项输出；`history_analysis RUN` 核对前缀并汇总干预；`scale_comparison RUN` 生成同题变化与答辩图；`audit RUN` 复核本轮六个归档、权重与正式预测；`report RUN docs` 在 docs 生成原稿补充版和独立实验报告。合法的官方缺分保留在原始记录中，部分组仅对共同有分的题目描述均值。

本轮裁判使用量按厂商回执计量，已结算请求根据缓存命中量按高峰价取上界，未决请求保留整笔预留。接近总限额后停止新请求。[厂商价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) · [本轮结果与覆盖范围](../../../outputs/pa_opsd/v3_full_20261127_run1/结果索引.md)
373 题教师 SFT 的 140 条评分已全部归档。项目根目录运行 `python -m scripts.experiments.action_distillation.compare_teacher_sft outputs/pa_opsd/v3_full_20261127_run1` 可从已有逐题评分重新生成同规模对照、区间和计费汇总。输出为 `scale/teacher_sft_completion/paired_summary.json` 和 `paired_by_id.jsonl`。实际裁判运行使用 `judge v3_teacher_sft --scale --complete-teacher-sft`，复核结果只需运行本地比较。[完整结论](../../../outputs/pa_opsd/v3_full_20261127_run1/scale/teacher_sft_completion/同规模训练结论.md)


## 教师读到指明的历史后如何改变诊断

训练前的机制排查。输入为原 A 种子 20261127 的逐题材料与真实采样前缀，教师为冻结的 Qwen2.5-7B-Instruct 裸模型。只在第二次前向中指明一条已出现在公开输入中的、严格早于当前题的相关记录。四个内部标签的条件概率用于构造训练信号。正式学生性能另走 LongTutor 固定官方协议。

入口为同目录的 `teacher_evidence_probe.py`。AutoDL 运行 `python teacher_evidence_probe.py --bundle <含 manifest.json 和 paired_inputs.jsonl 的目录> --base-pin <A 组 base_verification.json> --model <裸模型权重目录> --out <新逐题结果.jsonl> --smoke`，去掉 `--smoke` 并指定新输出路径可打分所有入选样本。先读取真实诊断前缀，再在两次前向中记录金标概率差。中断的逐题结果保留，复跑使用新输出路径。试验状态与选题范围见 [本轮清单](../../../outputs/pa_opsd/evidence_teacher_probe_20261201_r1/manifest.json)。

## 固定教师起草一半训练回复

`v3.py --arm pa_mixed --start-from-base --material records` 从当前 bundle 的 assignment.json 读取训练回复来源；protocol.json 记录该清单的 SHA256。训练时，每类错因的 18 题由固定教师与学生各生成 9 条，教师用 A 原有私有材料生成完整决策与首步。学生用公开输入学习相同前缀上的动作 KL、话术 JSD 和格式损失。每题生成者记在 steps.jsonl，清单哈希及数量记在 receipt.json。

[本轮配置与分配](../../../outputs/pa_opsd/mixed_rollouts_20261201_r1/assignment.json)。训练包 gpu_inputs.zip 解压到 AutoDL 的 /root/autodl-tmp/mixed_rollouts_20261201_r1 后执行 bash run.sh，依次运行 4 题试跑、72 题正式训练、2 题官方推理检查和 140 题官方生成。评分沿用第 1.1 节原 A 的 LongTutor 官方脚本、数据及 DK 裁判版本，主指标为诊断 Macro-F1。
