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

## 官方长历史下只训练诊断标签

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
# 可选正式语义评分。诊断预实验先在本地复用预测、核对标签；需要语义评分时显式选 DeepSeek。
export OPSD_EVAL_PROVIDER=deepseek
python -m "$M.eval_official_labels" score --bundle "$DEV" --generation "$RUN/dev" --out "$RUN/score"
python -m "$M.eval_official_labels" score-base --bundle "$DEV" --out "$RUN/score_base"
```

已经准备好的 inputs 可直接从训练命令开始。重建时优先用复现分词环境 Transformers 4.52.4、tokenizers 0.21.4。推理节点需要项目代码及完整的 DEV 目录，原有提示校验会核对清单全部 13 个文件，包括历史适配器和运行环境锁文件。评分节点使用项目已有 DK 评测环境及归档 LongTutor 评分依赖。

smoke 每类选最长的一道，做一次真实更新。正式 420 题重新从零增量开始。生成端调用原始 `eval_ai_tutor.py`，先做两道试跑，至少一份回复通过官方校验后再生成 140 份完整回复。评分端调用原始 `compute_ai_tutor_eval_metrics.py`，需要正式语义评分时，两组使用 DeepSeek 官方接口及 `deepseek-flash`。预实验先复用已有回答，在本地配对核对诊断标签，标明分母与失败数。本地诊断单项复核读两种模式的 `summary.json` 和 `paired.jsonl`。付费语义评分单列，读取 `score/official_summary.json` 和 `score_base/official_summary.json`，并核对 `judge_version.json`。复用历史评分前核对预测哈希、样本、脚本及裁判版本。运行状态与回执见 [实验留痕](../../../docs/实验留痕.md)。

固定前缀排查将基座生成的三个记忆回答重排成训练所用的 JSON 前缀。对同一题，两组使用逐词元相同的前缀和同一套四个完整英文候选。用同一 Transformers BF16 实例开关 LoRA，记录每个候选的 token 对数概率之和，取总分最高的一项。保存逐题四类分数、选中的标签和空前缀标志。这个排查采用四选一，正式评测由 vLLM 自由生成完整回复。两种模式用各自的同权重基座作对照，若差异只出现在自由生成，需要结合生成日志区分前缀、格式和推理实现的影响。去掉 `--train-run` 和 `--out` 可在本地用固定分词器检查全部 140 题，无需 GPU。

仓库提供实现和入口。复跑需要原实验的冻结划分、预测、基座权重及评测包。固定前缀的分块评测复用完整注意力上下文。真实 7B 的 89 道重叠题中，BF16 分块前后基座有 6 道、训练模型有 1 道改变首选标签，因此两组统一使用同一分块设置。

## 金标教师 OPSD、断点续训与官方评测

本轮在旧 SFT 的同一 420 题划分上训练 Qwen2.5-7B-Instruct。学生按官方提示读取 199 条历史并生成记忆回答与英文诊断。固定教师关闭学生 LoRA，在同一前缀额外读取该训练样本的 LongTutor `diagnosis`。只在学生实际生成的诊断值 token 上计算全词表 KL(T‖S)，题内先平均，再除以本批尝试的题数。未生成诊断的题保留在分母。教师前向筛查与学生官方评测是两个独立实验。

需要自行提供基座、冻结的训练及开发 bundle，以及固定版本的 LongTutor 官方脚本。训练包来自本目录的 `official_labels.py`，包含 `train.jsonl`、`audit.jsonl`、`manifest.json`；另需 `verified_base` 核验的 `base_verification.json`。部署时加载同一基座。开发协议固定在 ba40af3b9e976f5960c42a15a645c0e9c3a7d718。以下命令从仓库根目录执行，路径用本机实际文件替换。正式训练命令与恢复命令按情况选其一，输出目录必须是新目录。

```bash
python -m scripts.experiments.diagnosis_probe.official_opsd_smoke --formal --model "$MODEL" --bundle "$TRAIN_BUNDLE" --out train
python -m scripts.experiments.diagnosis_probe.official_opsd_smoke --formal --model "$MODEL" --bundle "$TRAIN_BUNDLE" --resume interrupted/checkpoint.pt --out resumed
```

种子 42，每批 4 题，一轮 105 批。每批保存适配器、AdamW、CPU/CUDA 随机状态、顺序和回执至最近断点。北邮运行包使用的模块名是 `official_opsd_speed.py`，其文件内容与此处发布的 `official_opsd_smoke.py` 一致。四题工程短批使用单独的 `panel.jsonl` 输入并省略 `--formal`。

最终开发评测用 Linux 导出完成后的断点，再在 vLLM 评测环境中生成。导出目录与断点位于同一文件系统，以硬链接保留对应断点。示例假设最终训练目录为 `train`；若从断点恢复，将两处训练路径换成最终运行的目录。生成前核对 420 题顺序、105 批回执、权重 SHA-256 和适配器逐张量相等。评分可在另一台机器上运行，使用同一开发 bundle、导出的快照回执与生成目录。

```bash
bash scripts/experiments/diagnosis_probe/export_opsd_snapshot.sh train snapshot_420
PYTHONHASHSEED=0 python -m scripts.experiments.diagnosis_probe.generate_opsd_snapshot --bundle "$DEV_BUNDLE" --model "$MODEL" --snapshot snapshot_420 --order train/order.json --output dev420
python -m scripts.experiments.diagnosis_probe.score_opsd_snapshot --bundle "$DEV_BUNDLE" --dev dev420 --snapshot-receipt snapshot_420/receipt.json --result scored420
python -m scripts.experiments.diagnosis_probe.eval_official_labels score-base --bundle "$DEV_BUNDLE" --out scored_base
```

前两条评测命令对应最终 420 题权重。主对照为裸基座在同一 140 题上的官方预测，旧 SFT 另列。评分使用 `deepseek-v4-flash`，运行端设置自己的 `BUPT_API_KEY`。模型权重、训练样本、冻结开发包和访问凭据由运行者单独提供。

教师零更新对照见 [privilege_method_probe.py](../opd_evolver/privilege_method_probe.py)。用 `python -m scripts.experiments.opd_evolver.privilege_method_probe --help` 查看准备和前向命令；准备步骤会校验归档训练样本及既有前缀。该探针比较公开输入、诊断金标、金标加引证历史及金标加匹配对照历史。
