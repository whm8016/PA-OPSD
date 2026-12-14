# LongTutor 诊断原因排查

用原始 Qwen2.5-7B-Instruct 和 420 道 Gold 普通 SFT 的已存检查点对比，检查候选标签排序和显式历史统计的作用。每组使用固定 stage2 140 道选先验校正强度，固定开发 140 道看结果。烟测从 stage2 取 16 道，每类 4 道。实验指标为四类诊断的离线分析，完整 LongTutor 评测仍使用固定上游的原始流程。

## 本地准备和检验

```text
python -m scripts.experiments.diagnosis_probe.offline prepare --output <新的本地准备目录>
python -m scripts.experiments.diagnosis_probe.offline statistics --bundle <本地准备目录> --output <新的统计基线报告目录>
```

`prepare` 核验已冻结的输入、训练收据和适配器，将原始历史对到逐题输入。统计按当前题与历史记录的共有知识点计算。没有有效分母时正确率记为空，找不到答对记录时时间差也记为空。CPU 逻辑回归需要 scikit-learn。缺失值填充、标准化和逻辑回归只在 stage2 拟合，固定在开发集评分。

准备目录下的 `autodl.zip` 含推理代码、无标签输入和已校验的 LoRA。`references.jsonl` 中的金标留在本地。`local_manifest.json` 记录固定输入、历史来源和训练收据哈希。

## AutoDL 推理

一张 24 GB 或更大显存的卡即可串行完成两组。分机运行时优先克隆同一份带模型缓存的镜像，保证 PyTorch、Transformers 和 PEFT 版本一致。已训练 SFT 的环境为 Transformers 4.57.1、PEFT 0.17.1、PyTorch 2.7.0+cu128。解压同一包，基座用 `base`，现有 SFT 用 `sft`。`MODEL` 指向原来评测用的固定 Qwen2.5-7B-Instruct BF16 权重目录。

```bash
ARM=base
MODEL=/root/autodl-tmp/longtutor_gold_ba40af3/qwen_bf16
python run.py --bundle . --model-dir "$MODEL" --arm "$ARM" --phase smoke --output "runs/$ARM/smoke"
```

先检查两组的 16 道是否能逐题对齐，以及原输入、加统计两种条件是否稳定到达诊断位置并产出四个有限分数。失败的逐题记录也保留。如果大批未到达诊断字段，先看是字段顺序还是生成上限，再决定是否统一修改运行设置。试跑通过后，分别给 `ARM` 赋值为 `base` 和 `sft`，执行以下命令。

```bash
python run.py --bundle . --model-dir "$MODEL" --arm "$ARM" --phase full --output "runs/$ARM/full"
```

全量每个模型做 140 道 stage2 原输入，以及 140 道开发题的原输入、加统计输入，共 420 次前缀生成。原输入是项目固定的 memory 优先提示。同一前缀下累加四个完整标签各自的 token 对数概率，计分到英文标签最后一个词。逐题保存生成原文、诊断前缀、候选分数、原输入诊断位置的最后层向量和运行状态。生成没到诊断位置的题留在分母。断点续跑沿用原目录和运行设置，已写完的题直接跳过。

## 本地对照

将两组的 `settings.json` 和 `predictions.jsonl` 分别拉回本地。检查两组除检查点外的生成配置一致，再做配对汇总。

```text
python -m scripts.experiments.diagnosis_probe.offline compare --bundle <本地准备目录> --base <基座结果目录> --sft <SFT结果目录> --output <新报告目录>
python -m scripts.experiments.diagnosis_probe.offline linear-probe --bundle <本地准备目录> --inference <某一组全量结果目录> --output <新探针报告目录>
```

`compare` 对每个模型用 420 道 SFT 的类别频率作先验，从 stage2 选 `τ`，并输出开发集原始标签排名、相对第一名的分差、四类 Macro-F1、混淆矩阵及每类得失题数。比较原输入与加统计输入时两组都用 `τ=0`。`linear-probe` 直接用已经保存的向量在本地拟合，可以等首轮结果再决定。人工金标证据对照留作后续逐题排查。

## diagnosis 字段加权与金标 memory 对照

`baseline.py prepare` 复用 2026-11-25 普通 SFT 的预测和固定 Gold 划分，生成 `training.zip`、`evaluation.zip`、运行协议与本地审计。可用原模型保存的 tokenizer 预检。两个包解压到同一个新目录。

```text
python -m scripts.experiments.diagnosis_probe.baseline prepare --tokenizer outputs/pa_opsd/gold_evidence_first/opd_variants/anchor --output <新实验目录>
bash scripts/experiments/diagnosis_probe/run_baseline_gpu.sh <解压目录> <已核验基座目录> <训练环境Python> <vLLM环境Python> <新GPU结果目录>
```

- 金标对照冻结旧 420 条 SFT。把旧模型实际生成的 `memory` 和金标 `memory` 渲染成同一种 JSON 前缀，在原公开提示下分别打分四个英文标签。只读取 `memory` 的 `id` 和 `answer`，避免 `reason` 直接提示诊断。主结论来自两组前缀都可用的同题配对。另报告与旧原生前缀的差异，以及 140 题中补齐格式后的结果。若准确 `memory` 没有改善，仍可能是这些历史答案不足以区分错因。
- 加权 SFT 从原 7B 基座训练，用原 420 条、105 步、种子 42 和学习率 `2e-5`。仅诊断标签的交叉熵乘以 `8 × 归一化逆平方根类别权重`。8 在跑开发集前固定，用来提高这一小段标签的损失权重。损失分母仍为所有监督 token 数，其他 token 系数仍为 1。训练会保存短批验证、配置、日志、适配器和有效步数。训练失败时保留原目录，恢复前检查日志和已写入的检查点。
- 加权权重会用与旧 SFT 相同的四选标签前缀打分，并用固定 LongTutor `ba40af3` 原脚本、vLLM 0.9.2 生成 140 条完整教学预测。所有小批和完整输出分别保存。全量正式教学评分使用已核准的同版 DK 裁判，在本地单独执行。GPU 入口只调用本机模型服务。

把 `oracle_full`、`weighted_full`、`train_full` 和正式推理预测与日志回传，再分别对两组运行下列离线计分命令。`--bundle` 使用本地包含 `controls.jsonl` 的原准备目录。

```text
python -m scripts.experiments.diagnosis_probe.baseline score --bundle <本地实验目录> --source <回传的oracle_full或weighted_full> --output <新汇总目录>
```

`score` 写出逐题四标签分数和金标排名、四类 Macro-F1、混淆矩阵和各类得失题数。这些数字只用于诊断排查。封存测试集不参与此次选择。

`baseline_summary.py` 接受两份 `paired_by_id.jsonl` 和新模型的原始 LongTutor 生成结果，按官方输入的当前题号做 10,000 次配对重采样。离线诊断统一保留空预测，报告四类 Macro-F1、准确率与区间，并单独列出正式生成的空诊断数。教学质量仍由单独的官方裁判流程评估。

```text
python -m scripts.experiments.diagnosis_probe.baseline_summary --oracle <金标记忆逐题> --weighted <加权SFT逐题> --generated <official_140.jsonl> --output <新对照目录>
```

11 月 28 日 38789 实例回传验收后，在项目根目录运行 `python -m scripts.experiments.diagnosis_probe.baseline_judge`。该入口核对本轮权重的 140 条原始预测、固定上游提交和存档普通 SFT 分数，随后用原始 LongTutor 评分程序评新模型。裁判沿用旧运行的 `deepseek-flash`、温度 0、4 workers 和供应商缺省思考设置。接入层把上游的生成上限传给 DeepSeek 的 `max_tokens`。结果目录保留逐题评分、配对区间、逐请求用量和 2 元预算的运行账本。

## 先写可核验依据的两组强基线

[设计](../../../docs/LongTutor强基线实验设计.md)与[运行记录](../../../outputs/pa_opsd/strong_baseline_20261129/结果.md)说明配对条件、字段顺序、匿名量表与结论范围。以下命令拆开运行，每次训练使用新目录。

```text
python -m scripts.experiments.diagnosis_probe.evidence_sft prepare outputs/pa_opsd/gold_evidence_first/inputs_v1 <新训练数据目录>
python -m scripts.experiments.diagnosis_probe.strong_controls <新本地结果目录>
bash scripts/experiments/diagnosis_probe/train_evidence_arms.sh <实验包目录> <训练Python> <Qwen基座>
bash scripts/experiments/diagnosis_probe/generate_evidence_arms.sh <实验包目录> <原官方140题包> <Qwen基座> <vLLM-Python> <新生成目录>
```

训练包根目录包含 `training/` 及其哈希清单、基座 pin、共用训练源码和两组输入。生成前将本地匿名的 `blind.jsonl` 与单独保存的 `blind_key.jsonl` 放入包根目录。盲评只把匿名文本、标准解、题目、可见日志给冻结的本地模型；身份表仅用于组织顺序和揭盲。先跑最长四题训练，两题正式生成成功后使用相同参数生成完整 140 题。每组保留原始 JSONL、训练及推理回执和权重。教学盲评额外保存原文、配置、逐字引文校验和次序翻转结果。

11 月 29 日的两组官方评分分别止于 24/140 与 18/140，用户已要求停用 DK，保留已完成的评分和用量记录。

## 题干与历史统计的诊断基线

从仓库根目录运行以下两个本地 CPU 实验，输出目录须为新目录。需要 NumPy、SciPy 和 scikit-learn（归档版本见 summary.json）。输入来自本目录 `strong_controls.py` 生成的特征包及既有固定训练、开发提示。第一步在 420 条上分组五折选择树深，对照十项统计逻辑回归并归档折分、阈值和逐题结果。第二步复用相同折，固定逻辑回归超参，比较题干、历史统计、两者合用，在开发集及未参与拟合的 stage2 各 140 条上计算四类 Macro-F1、混淆矩阵和配对区间。

```text
python -m scripts.experiments.diagnosis_probe.history_tree outputs/pa_opsd/strong_baseline_20261129/local <新树结果目录>
python -m scripts.experiments.diagnosis_probe.question_history outputs/pa_opsd/strong_baseline_20261129/local <树结果目录> <新题干结果目录>
```

已运行，逐题结果、限制与后续训练设计见[题干与历史诊断基线](../../../outputs/pa_opsd/history_question_baselines/结果.md)。

## Qwen 诊断专训与分类器蒸馏

两组都只读官方提示中的可见历史与当前题，在回答的第一个位置对 A/B/C/D 四个词元归一化。按遗忘、概念缺口、步骤错误、迁移困难排序。金标组优化四类交叉熵；蒸馏组将金标交叉熵与教师分布交叉熵按 1:1 加权。每一条教师分布来自在另外四折上拟合的题干与历史统计逻辑回归。部署时给两个模型相同的四选一提示。此诊断子任务单独报告四类 Macro-F1。

```text
python -m scripts.experiments.diagnosis_probe.prepare_student <新输入目录>
python -m scripts.experiments.diagnosis_probe.train_student <输入目录> <本地基座> <base_model.json> <新输出目录> gold --smoke
python -m scripts.experiments.diagnosis_probe.train_student <输入目录> <本地基座> <base_model.json> <新输出目录> distill --smoke
```

两组试跑通过后去掉 `--smoke`，各用新目录运行一次。正式每组 420 条、105 次更新，同样的种子 42、批次次序、每 4 题更新一次、学习率 2e-5、NF4 与 LoRA rank 8。产物有适配器、带哈希的回执和 140 条预测；开发标签仅在本地评分时读取。输入包、运行记录与归档在 `outputs/pa_opsd/diagnosis_student_420/run1/`。
## 官方长历史下只训练诊断标签

同一 Qwen 起点的官方格式 OPSD 四题短批从 `official_opsd_smoke.py` 启动。输入为旧 420 题冻结训练集中按旧短批清单选出的四条官方公开提示、独立的训练金标以及已登记基座的校验表。学生自己贪心生成原版 JSON 的三道记忆回答及诊断，教师在同一轨迹上仅额外收到诊断金标，训练端按实际生成的完整诊断标签 token 取全词表 KL(T‖S)，先在题内平均，再按四题平均。NF4 QLoRA 的投影、初始化、学习率与旧 SFT 共用实现。入口只执行一次更新，并保存单题原始 token、各段耗时、适配器和冻结教师回执。它用于真机方法验证和测时。模型开发成绩须另用同一原版 LongTutor 评测器与裁判，对两组的完整预测统一计分。[部署与运行记录](../../../outputs/pa_opsd/official_opsd4_20261209_13867_r1/)

```bash
python -m scripts.experiments.diagnosis_probe.official_opsd_smoke --bundle bundle --model /path/to/Qwen2.5-7B-Instruct --out new_run
```

2026-12-09 短批修订。在 3000 token 上限仍停在结构正确的记忆回答字符串内，该题保留原文、样本 ID 和记忆截断状态，诊断损失贡献为零。其余题的诊断 KL 各占整批的四分之一。回执分别记录尝试数和产生监督的题数。四题均缺监督时记录零步并退出。某道题缺监督时的一次更新仅验证训练链路，四类覆盖情况需另看样本清单。记忆题号没有直接训练损失，开发评测仍走原版 LongTutor。

正式训练在同一入口显式加 `--formal`，传入含已核验的 train.jsonl、audit.jsonl、manifest.json 和 base_verification.json 的 bundle。沿用旧 SFT 的种子 42 和打乱顺序，每 4 题一批，共 105 批。首次有效更新直接计入正式训练并核对教师与适配器。学生自主生成中缺少有效诊断的情况保留原文、原因和分母。首批全空结束运行；后续全空批计零步。每批原子保存最近一次完成批的模型、AdamW、样本位置和随机状态，发生中断时用同一代码、数据和基座在新输出目录加 `--resume 原输出目录/checkpoint.pt`。正常结束后总回执指向最后一批适配器。140 题开发生成和旧 SFT 预测使用同一原版 LongTutor 协议。[正式运行材料](../../../outputs/pa_opsd/official_opsd420_55053_20261209_r1/)

本实验检验 Qwen2.5-7B-Instruct 能否通过 420 道金标题提高官方完整回复中的诊断能力。主对照是同一基座在相同 140 道开发题上的已有官方预测。同数据训练的统计分类器作为另外的参考。这个对照同时调整提示、监督位置和优化预算，因此无法单独估计每项的因果贡献。

**输入和损失**　`official_labels.py` 调用固定 LongTutor `ba40af3` 的 `_build_prompts` 和 `build_messages`，逐题比对原始基座推理时的提示哈希。每题保留完整历史、当前题与三个记忆问题，采用官方默认提示。420 条来自既定训练子集。开发 140 条独立用于自由生成。

训练时 JSON 的前三个记忆回答取自同一题的基座预测。409 条使用已解析的模型回答，11 条使用官方失败记录中的空回答。按官方顺序重建 JSON 至诊断位置，保留这段文本作上下文。重建会规范空格和换行；正式测试时，更新后的学生自行生成前缀及全部后续字段。这仍是训练和部署的一项差异。损失仅覆盖英文诊断值的所有 token，按全词表逐 token 交叉熵先在题内取平均，再对四道题等权平均。因果模型中，诊断之后的字段不影响这个损失。训练序列在诊断值末尾结束。

**训练配置**　裸基座上新建 NF4 QLoRA，秩 8、alpha 16，覆盖四个注意力投影和 MLP 的 gate、up、down 投影。学习率固定为 1e-4，AdamW，每 4 题更新一次，种子 42，一轮共 105 步。逐步保存样本 ID、损失与裁剪前梯度范数。回执记录各层有效权重变化 `(alpha/r) * B @ A` 的 Frobenius 范数和逐元素 RMS。正式推理沿用历史基座评测的 BF16 vLLM。

从仓库根目录运行。以下为 Linux 命令，训练环境使用支持 `logits_to_keep` 的 Qwen2 Transformers、PEFT、bitsandbytes 及 BF16 CUDA。训练入口在加载 PyTorch 前默认启用可扩展显存段及 0.8 的缓存回收阈值，以适应 24 GB 卡上长度不同的完整历史。可通过 `PYTORCH_CUDA_ALLOC_CONF` 覆盖，实际环境值记录在 `config.json` 的 `allocator_env`。数据准备也可在本地完成，传输生成的 inputs 目录及基座指纹即可。

```bash
export PYTHONHASHSEED=0
M=scripts.experiments.diagnosis_probe
RUN=outputs/pa_opsd/official_diagnosis_420
PIN=outputs/pa_opsd/gold_split_20261120/pa_opsd_gold_20261120/base_model.json
DEV=outputs/pa_opsd/longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle
# MODEL 指向固定的原始 Qwen 模型目录。EVAL_PY 指向 vLLM 0.9.2 环境的 Python 绝对路径。
python -m "$M.official_labels" --tokenizer-dir "$MODEL" --out "$RUN/inputs"
python -m "$M.train_official_labels" --inputs "$RUN/inputs" --model-dir "$MODEL" --pin "$PIN" --out "$RUN/smoke" --smoke
python -m "$M.train_official_labels" --inputs "$RUN/inputs" --model-dir "$MODEL" --pin "$PIN" --out "$RUN/train"
python -m "$M.eval_official_labels" infer --bundle "$DEV" --train-run "$RUN/train" --model-dir "$MODEL" --eval-python "$EVAL_PY" --out "$RUN/dev"
python -m "$M.fixed_official_prefix" --bundle "$DEV" --model-dir "$MODEL" --train-run "$RUN/train" --out "$RUN/fixed_prefix" --mlp-chunk-tokens 2048
python -m "$M.summarize_official_labels" --bundle "$DEV" --run "$RUN" --mode free --out "$RUN/diagnosis_free"
python -m "$M.summarize_official_labels" --bundle "$DEV" --run "$RUN" --mode fixed --out "$RUN/diagnosis_fixed"
# 可选正式语义评分。诊断预实验先在本地复用预测、核对标签。语义评分默认走北邮。
export OPSD_EVAL_PROVIDER=bupt
python -m "$M.eval_official_labels" score --bundle "$DEV" --generation "$RUN/dev" --out "$RUN/score"
python -m "$M.eval_official_labels" score-base --bundle "$DEV" --out "$RUN/score_base"
```

已经准备好的 inputs 可直接从训练命令开始。重建时优先用复现分词环境 Transformers 4.52.4、tokenizers 0.21.4。推理节点需要项目代码及完整的 DEV 目录，原有提示校验会核对清单全部 13 个文件，包括历史适配器和运行环境锁文件。评分节点使用项目已有 DK 评测环境及归档 LongTutor 评分依赖。

smoke 每类选最长的一道，做一次真实更新。正式 420 题重新从零增量开始。生成端调用原始 `eval_ai_tutor.py`，先做两道试跑，至少一份回复通过官方校验后再生成 140 份完整回复。评分端调用原始 `compute_ai_tutor_eval_metrics.py`，两组的正式语义评分默认使用北邮 DeepSeek V4 Flash。预实验先复用已有回答，在本地配对核对诊断标签，标明分母与失败数。本地诊断单项复核读两种模式的 `summary.json` 和 `paired.jsonl`。付费语义评分单列，读取 `score/official_summary.json` 和 `score_base/official_summary.json`，并核对 `judge_version.json`。复用历史评分前核对预测哈希、样本、脚本及裁判版本。运行状态与回执见 [实验留痕](../../../docs/实验留痕.md)。

固定前缀排查将基座生成的三个记忆回答重排成训练所用的 JSON 前缀。对同一题，两组使用逐词元相同的前缀和同一套四个完整英文候选。用同一 Transformers BF16 实例开关 LoRA，记录每个候选的 token 对数概率之和，取总分最高的一项。保存逐题四类分数、选中的标签和空前缀标志。这个排查采用四选一，正式评测由 vLLM 自由生成完整回复。两种模式用各自的同权重基座作对照，若差异只出现在自由生成，需要结合生成日志区分前缀、格式和推理实现的影响。去掉 `--train-run` 和 `--out` 可在本地用固定分词器检查全部 140 题，无需 GPU。

仓库提供实现和入口。复跑需要原实验的冻结划分、预测、基座权重及评测包。固定前缀的分块评测复用完整注意力上下文。真实 7B 的 89 道重叠题中，BF16 分块前后基座有 6 道、训练模型有 1 道改变首选标签，因此两组统一使用同一分块设置。

## 训练集诊断与类别加权对照

本轮以同一批 420 题上的未加权学生为对照。先对原始基座和已归档学生做 BF16 固定前缀四选一，再从原始 Qwen 重训一个类别加权学生。类别权重取 420/(4×该类题数)，按题内英文标签 token 的平均 CE 乘权，再将四道题的结果除以 4 做梯度累积。日志中的 losses 和 mean_loss 保留原始 CE，mean_objective 是此次优化的加权均值。训练集前向取四个完整英文标签的对数概率和，复用未截断前缀、既有基座记忆答案和旧开发集打分口径。train_summary.json 含各类命中、分母、召回、混淆和 Macro-F1。开发集主比较是两名学生的自由生成诊断单项离线复核，保留全部 140 题。基座及统计分类器作为参照。

沿用上一节 MODEL、PIN、DEV、EVAL_PY、RUN、M 和 PYTHONHASHSEED。OLD 指向上轮含 train、dev 的归档目录，NEW 为本次新运行目录。远端目录按实际挂载调整。小批通过后运行全量。

```bash
set -e
OLD="$RUN/run_13867_r2/runs"
NEW="$RUN/class_weighted_r1"
score_train () {
    python -m "$M.fixed_official_prefix" --bundle "$DEV" --model-dir "$MODEL" --train-inputs "$RUN/inputs" --train-run "$1" --out "$2" --mlp-chunk-tokens 2048 "${@:3}"
}
score_train "$OLD/train" "$NEW/old_train_smoke" --smoke
score_train "$OLD/train" "$NEW/old_train_scores"
python -m "$M.train_official_labels" --inputs "$RUN/inputs" --model-dir "$MODEL" --pin "$PIN" --out "$NEW/smoke" --class-weighting balanced --smoke
python -m "$M.train_official_labels" --inputs "$RUN/inputs" --model-dir "$MODEL" --pin "$PIN" --out "$NEW/train" --class-weighting balanced
score_train "$NEW/train" "$NEW/weighted_train_scores"
python -m "$M.eval_official_labels" infer --bundle "$DEV" --train-run "$NEW/train" --model-dir "$MODEL" --eval-python "$EVAL_PY" --out "$NEW/dev"
# 回传后可在本地运行
python -m "$M.summarize_official_labels" --bundle "$DEV" --run "$NEW" --unweighted-run "$OLD" --mode free --out "$NEW/weighted_vs_unweighted"
```

运行时先复核旧训练回执 SHA256 为 `2e693e0b4e512ae6e644e093cca1d23f0be5ef575aa4bd3f93526721fe3f21e7`。历史适配器、运行环境、种子、四题累积顺序和推理设置见各组回执。区间按当前题号配对重采样。若固定前缀打分中途失败，保留部分输出，新目录复跑，只有完整的 train_summary.json 用于汇报。封存集保持封存。

## 同题不同学生的历史证据盲审

在仓库根目录运行下面两条命令。第一条从固定训练和开发清单及原始预测生成同题清单、公开盲包和受限映射。第二条在审阅者锁定答卷后核验引用和时间。拆分取 train 或 dev，盲包与答卷的 SHA-256 应在解盲前分别锁定，输出目录应为新路径。

```text
python -m scripts.experiments.diagnosis_probe.history_pairs <新归档目录>
python -m scripts.experiments.diagnosis_probe.pair_evidence_material <归档目录> <拆分> <新材料目录> --blind-sha256 <盲包摘要> --answer-sha256 <答卷摘要>
```

训练审阅者只读取 blind.jsonl，开发审阅者只读取 dev_blind.jsonl。每条记录提供匿名编号、当前题、严格早于当前题的全部历史及原位置。每位审阅者只读所属盲包，判断更支持回忆失败、步骤错误或证据不足，给出首条引用的位置和题号、事实观察及另一解释仍可能成立的原因。答卷使用 blind_answers.jsonl 和 dev_blind_answers.jsonl。映射、预测、金标与解盲报告仅供分析。训练侧产物为候选辅助监督，开发侧为单条引用干预输入，均未经训练或推理。离线结果与原始样本见[逐题记录](../../../outputs/pa_opsd/history_pair_review_20261210_r1/逐题结果.md)。

## 同历史核验、逐次追加 OPSD 完整回复

在仓库根目录执行 `python -m scripts.experiments.diagnosis_probe.select_full_reply <新输出目录>`。使用 scikit-learn 1.9.1 和官方评测依赖。归档包括每个样本的选答来源、全部原回答、复用的官方逐题评分、官方汇总与训练开关。固定基座、SFT 和两个 OPSD 断点。选择器只用部署时可见的历史，所有分组先锁定选择，再加载评分。[2026-12-10 的 140 题结果、对照和方法限制](../../../outputs/pa_opsd/full_reply_selection_20261210_r2/结果.md)

## 单学生纠错续训

从已有最终 OPSD420 权重继续训练。入口 `python -m scripts.experiments.diagnosis_probe.corrective_replay` 支持 prepare、train、evaluate、score。从固定训练回放与折外教师选出 98 条纠错、41 条保护样本。部署依旧是原始 LongTutor 完整回复，无分类器和多候选。正式训练及评分命令、输入摘要、起点权重、已通过与待真机核验项见[开机前审计](../../../outputs/pa_opsd/corrective_replay_20261210_r2/开机前审计.md)。
