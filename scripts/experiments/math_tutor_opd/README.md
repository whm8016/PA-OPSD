# 数学错因补救的回复蒸馏

## 教师读错步原因的在线 token 蒸馏

北邮完整 7B 实现在 `bupt_note_opd.py`。使用先前金标 SFT 的完整 FP32 LoRA 文件，同时初始化并逐项核对可训练学生和固定教师；两者共用一个冻结的 BF16 基座。全词表正向 KL 作用于学生在每题实际采样的最多 24 个 token。正式入口由 `outputs/math_tutor_opd/bupt_note_opd_20261212_r1/operate.py` 调度，上传的模型、模板和输入清单与同版本真机短批绑定，回传后在本地评分。[真机方案、数据与逐次回执](../../../outputs/math_tutor_opd/bupt_note_opd_20261212_r1/)。

学生读取题干与截至当前学生发言的公开历史，生成下一句辅导回复。训练记录含 `group, source, public, gold, reason, shuffled, donor`。作者下一句反馈 `gold` 与 EOS 提供回复交叉熵；人工核验的 `reason` 只进入本题错因组的教师消息。四组同一起点与题序，比较继续 SFT、公开教师、本题错因教师、同来源异题错因教师。教师在当前学生采样前缀上提供至多四次稀疏概率监督。部署与开发评测都只用公开输入。

从项目根目录执行以下命令。每次使用新运行目录名。启动器读取项目里已登记的模型和适配器，检查短批与正式运行的输入摘要。训练日志、每步采样及损失、LoRA 权重与实际更新量在各次运行的 `train/`，开发集逐题奖励在 `scores/`。

```powershell
python -X utf8 outputs/math_tutor_opd/step_token_opd_20261212_r1/launch.py short short_replication_01
python -X utf8 outputs/math_tutor_opd/step_token_opd_20261212_r1/launch.py formal formal_replication_01
python -X utf8 outputs/math_tutor_opd/step_token_opd_20261212_r1/paired.py outputs/math_tutor_opd/step_token_opd_20261212_r1/formal_replication_01
```

训练样本与开发集分别为 32 题和 48 题。开发结果按 MR-GSM8K、PRM800K 和学生作答正误分列，保留所有题。训练来源、起点、评分口径与扩大实验的条件见[本轮方案](../../../outputs/math_tutor_opd/step_token_opd_20261212_r1/方案.md)。

本入口用于受控短批和梯度审计。学生生成下一句教学回复。训练教师是共同 SFT 起点的固定适配器，与学生共享只读基座。直接监督覆盖参考回复与 EOS；蒸馏使用学生实际采样 token 前的完整词表分布，含实际采样到的 EOS。开发读出只用 V1 公开对话。作者按原规模训练 Qwen3-8B 的入口在其固定版本的 train.py。此处微型共同起点与官方论文分数分别登记。

## 输入、对照与划分

作者代码固定为 [ab850043](https://github.com/Kpetyxova/towards-aligned-math-tutor/tree/ab850043e62758ee92145b527f04d85f45f07b56)。准备其 train.py 和 data/training_sets 下 dialog_data_ft、dpo 两个子目录的原始 train 与 dev 四份 JSON.GZ。MathTutorBench 固定为 [6faed173](https://github.com/eth-lre/mathtutorbench/tree/6faed173ec2bef55cb899b2a3e0f93982f9cb176)。从项目根目录运行，每次使用新输出目录。

```bash
python -m scripts.experiments.math_tutor_opd.prepare --upstream outputs/math_tutor_opd/baseline_dev_20261212_r1/upstream --benchmark-repo .codex_tmp/math_tutorbench_20261212 --out outputs/math_tutor_opd/new_cases --count 2
python -m scripts.experiments.math_tutor_opd.train --model /path/to/local-hf-model --data outputs/math_tutor_opd/new_cases --out outputs/math_tutor_opd/new_run --device cpu --rollout-tokens 12 --eval-tokens 40
python -m scripts.experiments.math_tutor_opd.score --cases outputs/math_tutor_opd/new_cases/open_dev.json --short-run outputs/math_tutor_opd/new_run --model /path/to/pedagogical-rewardmodel --out outputs/math_tutor_opd/new_scores
```

两库热身与四道开放开发题取作者划分和项目既有题组划分的交集。先核验角色、时间边界和正误字段。各库各取一条标为正确与错误的开发发言，标签遵循作者规则，部分来自回合位置。受控更新与候选偏好读出采用作者 MR-GSM8K、PRM800K 错误作答偏好池，同一批样本供所有组使用。小样本实际来源按清单报告。错配解答来自同源同正误的另一道训练题。对题干做大小写与空白标准化、按题隔离；热身、更新及错配来源额外排除公开 benchmark 题干。语义近重复仍需在扩大训练前核验。

## 实际监督和评测

- 继续 SFT 使用偏好样本的优选回复做按 token 平均的 CE。DPO 复用作者 V1 DPO 提示及其额外换行，计算相对冻结 SFT 的序列对数概率差。单题一个优化步，作者的逐批归一权重在批大小为 1 时抵消，默认 β 为 0.3，优选序列 NLL 系数为 0.005。
- 缓存组在训练前一次性从共同起点采样。在线组在每步从当前学生采样。公开、本题和错配在线组分别给固定教师 V1、本题 V4、异题解法 V4 提示。每组学生始终只读 V1。CE 和 KL 各自按有效回复 token 平均，KL 默认系数 1。所有组使用同一批更新题、LoRA 层、步数和学习率，实际采样、前向 token 和耗时随组变化。
- steps.json 保存两端提示长度、采样 token、直接 KL 对 logits 和 LoRA 的梯度范数，以及联合梯度。summary.json、verification.json 保存各组起止权重、固定教师与基座校验。公开生成含空输出和长度上限。两条既有候选按平均 token 对数概率排序，平局半分。这个指标用于排查。开放回复用官方 1.5B Ped-RM 的静态奖励分比较，生成分严格高于参考计胜，分母含全部题。作者开发题上的这项读数单列；公共 Scaffolding 与 Hard 的原始生成入口为官方 main.py。
- 官方权重目录于 2026-12-12 只返回初始提交的 .gitattributes。现阶段采用公开基座、自己训练的适配器和本地裁判。正式阶段还需核对同规模 SFT/DPO、近重复、作者超参数以及真实设备的精度与显存。所有命令均无需外部语义 API。

[实验方案](../../../docs/数学错因补救_OPD方案与公开基准_20261212.docx)　[本轮留痕](../../../outputs/math_tutor_opd/)

## 2026-12-12 同规模开发实验与额外方法

正式开发题包采用 `--count 96 --warm-count 128 --dev-pairs 96 --open-per-stratum 8 --balanced`。四种数据来源固定，主实验逐组记录候选排序 96 题和开放生成 32 题，生成上限 144、在线采样 32。候选只做强制打分，可用 `--no-generate-pair-replies`。独立 MathTutorBench 确认集使用固定项目开发题，另取标准 40 题、Hard 20 题，和作者开发 32 题、候选题、训练源、此前四题探针均按题干隔离。按发布的任务提示与停止串生成，统一使用其 prompt_as_user 选项和关闭思考的 Qwen3 聊天模板。基准结果为开发子集。

在读取主实验分数前固定附加对照：参考教师在更新题的优选/劣选回复上分别计算公开与本题特权条件的平均 token 对数概率差。若特权使差值变大且特权条件排对两条回复，该题采用本题教师，否则采用公开教师。门控只读训练偏好。随机对照在各训练来源内部保留同样数量的特权教师，打乱使用题目。二者使用同一份 SFT 起点、同一批训练样本、同一采样和更新预算。主要比较门控对公开在线 OPD、完整特权 OPD、等量随机门控的逐题差；报告每项对照，即使没有涨点。预设不依照确认集排序选模型。

重复性检查预设第二训练种子 20261213。同一份题包和预算重新训练共同热身及各臂，分种子报告。候选排序和两个公开任务分别报告，跨题统一按原始题目配对，不把两次生成计成两道独立题。

## 确认集运行

`benchmark prepare` 通过固定提交核对任务文件，使用原版加载器和模板。训练完成后，在使用 CUDA 的项目根目录调用以下入口。每个子命令新建输出目录。作者开发的分数用先前的 score 入口。基准用独立的 benchmark_score 入口，它校验题包身份并调用发布评分器。

```bash
python -m scripts.experiments.math_tutor_opd.benchmark prepare --upstream outputs/math_tutor_opd/benchmark_dev4_20261212_r1/upstream --repo .codex_tmp/math_tutorbench_20261212 --pilot outputs/math_tutor_opd/benchmark_dev4_20261212_r1/manifest.json --dev outputs/mathdial_opd/prep_20261211_r2/dev.jsonl --cases outputs/math_tutor_opd/main_cases_20261212_r2 --out outputs/math_tutor_opd/new_benchmark_cases
python -m scripts.experiments.math_tutor_opd.benchmark generate --model /absolute/path/to/qwen3 --train /absolute/path/to/completed/train --input /path/to/benchmark/cases.json --out /new/generations --batch 6 --arms base anchor sft dpo cached online privileged swapped
python -m scripts.experiments.math_tutor_opd.benchmark_score --repo .codex_tmp/math_tutorbench_20261212 --upstream outputs/math_tutor_opd/benchmark_dev4_20261212_r1/upstream --model /path/to/pedrm/snapshots/b1cf3e323398713e10ed88a4dbfa27f4a8f3b8dc --cases /path/to/benchmark/cases.json --runs /path/to/generations --out /new/benchmark_scores
```

`--anchor-run` 读取完整训练的共同 SFT 起点。子运行须显式沿用同一题包、学习率、随机种子、rollout/解码长度和损失系数；可用 `--arms gated random_gate` 添加配对训练。公开 TutorRL-7B 同题零更新对照使用上游发布提交 db2b934，逐文件哈希校验。其 Qwen2.5-7B 底座与本项目 Qwen3-8B 不同。[发布权重](https://huggingface.co/eth-nlped/TutorRL-7B/tree/db2b934bb6894d801842f24d4dda5ece5a7f1072)

## 一条实际训练记录

正式题包 warm.json 的 MathDial 记录 5000356 讲的是买水果。学生已算出 3 公斤苹果共 6 美元，却回答每公斤 6 美元。public 包含教学指令、题目以及这段学生推算，止于下一句教师回复之前。chosen 保存原教师的一句话，请学生解释如何得到答案；rejected 在该热身样本中为 null。privileged 在相同历史后追加作者的 False 标记和每公斤 2 美元的参考推导。模型学的是可直接回复学生的文本，本次没有独立 move 分类头。正式偏好更新换用有 chosen 和 rejected 的 MR-GSM8K 或 PRM800K 样本。字段名是本项目从作者已发布训练记录构造的运行格式，原始 MathDial 下载文件会显示另一套字段。[实际热身记录](../../../outputs/math_tutor_opd/main_cases_20261212_r2/warm.json)

跨数据源对照独立于主实验。在主实验开放生成和确认集评分前锁定 MathDial 与 SocraTeach 分开训练，各 32 条、作者正误各 16；各从种子 20261212 的同一模型出发做 SFT、公开在线、本题及错配 OPD。固定开发 32 题、确认 60 题、优化步数、采样与读出预算。入口 prepare 的 --feedback-update-source 选择训练来源，train 的 --transfer-update 明确允许仅替换更新折。两种训练源没有原生负例，因此每种来源都有自己的同预算 SFT 对照。

初拟每个来源 48 条，MathDial 的 48 个更新题和 48 个严格互斥的同标记供体无法同时抽足。按同一标准将两库均缩到 32 条；此前生成的 SocraTeach 48 题包保留为制包记录。

## 独立的 TutorRL 教师

学生使用 Qwen2.5-7B-Instruct。训练 CLI 的 strong 组用学生当前公开回复的采样 token 计算正向 KL，叠加作者回复的 CE。传入固定发布模型和文件清单时，入口逐文件核验，比较词表与实际公开前缀 token，结束时复算教师权重和固定输入 logits。对照组 sft、online 分别使用相同 CE，以及相同 CE 加热身教师 KL。每个学生适配器从共同热身起点复位。

```sh
python -m scripts.experiments.math_tutor_opd.train --device cuda --model /path/to/qwen2.5-7b-instruct-a09a354 --teacher-model /path/to/tutorrl-7b-db2b934 --teacher-manifest /path/to/tutorrl_fetch_20261212_r1/manifest.json --data outputs/math_tutor_opd/main_cases_20261212_r2 --out /new/run --arms sft online strong --rollout-tokens 32 --eval-tokens 144 --no-generate-pair-replies
```

native_cases 可把作者数据转换为部署时的公开数学教师提示。使用 --source、--tokenizer、--config、--template、--out。config 指定官方 scaffolding_generation.yaml，template 指定 TutorRL 发布的 tokenizer_config.json。构造时同时导出 training_prompts.json，仅含更新折公开问题；用 benchmark generate --released 生成这些训练题的教师答案，再为 native_cases 传入 --teacher-run 和新的输出目录，只有 update 的 chosen 随之改变。对两种标签各跑 sft 和 strong。benchmark generate 传 --tutorrl-template 使学生使用相同的公开教学指令，入口按训练回执核验模板。--exclude-cases、--standard-count、--hard-count 用于从批准开发折生成新的基准题清单。分数为本地 Ped-RM 评估的开放回复胜率。

[本轮方案、数据与短批](../../../outputs/math_tutor_opd/strong_teacher_21647_20261212_r1/方案.md)

### 正向和反向 KL 对照

外部教师读取哪种训练信息由 `--strong-teacher-input public|privileged|swapped` 指定。默认使用公开历史。后两项固定学生、作者回复 CE、更新题、在线采样和教师权重，只给教师追加本题或同正误异题的参考解法。训练步骤保存实际教师前缀 token 的 SHA-256；学生的 CE、采样、蒸馏预测和部署生成始终采用公开历史。

在相同 strong 组命令中传 `--strong-kl-direction reverse`，保留相同的固定 TutorRL、热身断点、训练样本、参考回复 CE 与学生在线采样。默认 forward 按教师分布加权下一 token 差异，reverse 按学生分布加权。两者在学生自产的同题前缀上对全词表准确求和、按回复位置平均。样本 token ID 作为固定前缀，梯度来自该位置的条件分布。步骤回执含实际 kl_direction。筛查与新题确认各保留原始对照及完整分母。[Agarwal 等，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html)

本地基准计分可选 `--reuse-official-scores 评分目录1 评分目录2`。仅在同一台机器、相同固定 CPU FP/BF16 配置时传入已核验的直接评分记录。按官方格式化后的整段消息取摘要，包括评估器系统消息、题面、参考推导、学生历史和候选回复。两个独立来源的分数须完全一致，复制目录或重复预测集合不增加票数。每组命中的第 1、65 等项在当前模型上重算，任何不一致都会中止。回执记录源文件摘要、复用数和当场重算数。未提供来源时仍逐条直接评分。

## 公开对话自我修订与在线候选偏好

`python -m scripts.experiments.math_tutor_opd.public_revision revision --help` 列出本地生成参数。输入为有题目和公开对话的 casepack，服务须为 loopback 地址。生成入口只读取题干与对话，在同一初稿后分别做普通评阅和错步复算，再改写给学生的话。逐次消息、原文、token 数与停止原因保存在 rows.json。每次用新的输出目录；中断时相同配置和程序可接续已完整保存的题目。实验同时比较直接回复与同预算普通修订。[固定新 48 题、运行与计分入口](../../../outputs/math_tutor_opd/local_revision_20261212_r1/方案.md) · [Self-Refine 方法论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html)

`python -m scripts.experiments.math_tutor_opd.pair_opd --help` 列出训练参数。学生每步从同一公开前缀抽两条回复，冻结 Ped-RM 给分。两条回复的教师分数和学生的平均 token 对数概率分别经 softmax 后计算 KL，叠加同一金标反馈的 CE。SFT、真实奖励、逐来源乱序奖励三个学生共用 LoRA 热身起点。短批另测真实偏好梯度相对于均匀标签梯度的差。训练写出三组适配器、每步采样 token、奖励、公开回复及冻结复算。运行目录中的 launch_panel.py 提供完整短批与筛查命令所需的模型和数据路径，audit_and_score.py 负责校验输入对应、运行固定版本 Ped-RM，并单独计算人标偏好选中数。[公式、三组对照与门槛](../../../outputs/math_tutor_opd/local_pair_opd_20261212_r1/方案.md) · [启动参数](../../../outputs/math_tutor_opd/local_pair_opd_20261212_r1/launch_panel.py)

## MR-GSM8K 首错定位的五折教师与在线蒸馏

入口 mr_step_teacher.py 在按题分开的训练折拟合公开、本题标准解和异题标准解教师，写出折外概率与冻结摘要。mr_step_policy.py 在固定表示上更新停止或继续的残差头，比较 SFT、在线、固定访问与置信选择对照。两个入口均可通过 python -m scripts.experiments.math_tutor_opd.<模块名> --help 查看参数。真实短批回执绑定特征、标签及教师缓存。公开数据格式、复跑入口和历史预算见[本轮说明](../../../outputs/math_tutor_opd/mr_full_step_20261212_r1/README.md)。

## 公开前缀读出与完整停止分布

训练后的首错诊断可直接从工作区根目录运行。准备 UTF-8 JSONL，每行含一道题的 `question` 与按原步号排列的字符串列表 `steps`，可附 `id`。例如一行可以写为 `{"id":"pencils","question":"Six packets contain four pencils each. Five pencils are given away. How many remain?","steps":["Six times four is 24.","24 minus 5 is 29."]}`。

```powershell
python -X utf8 -m scripts.experiments.math_tutor_opd.predict_first_error --input samples.jsonl --mode live --seed 20261212
python -X utf8 -m scripts.experiments.math_tutor_opd.predict_first_error --input samples.jsonl --mode submitted --seed 20261212
```

`live` 每次只运行截至当前步的前缀，首次低于开发集阈值即停止，输出实际观察的步数。`submitted` 等整份作答提交后再选概率最大的首错位置。两者均返回 `first_error`、对应原文及概率，正数为从 1 开始的步号，0 表示模型判定全对。固定运行包必须包含当前工作区已校验的 Skywork 权重、三份训练头及相应校准记录。实验大批量评测使用一次因果前向取得所有步分数；逐步实时入口用独立前缀前向，BF16 内核可产生细微数值差异。

prefix_readout.py 根据当前继续 logit 与此前步骤的累积均值计算公开分数，选择第一个严格低于封存阈值的步骤。stop_trajectory.py 对继续或首停的完整分布计算以学生访问概率加权的反向 KL，支持固定访问与停止访问梯度对照。[读出与独立新题](../../../outputs/math_tutor_opd/prefix_readout_20261212_r1/README.md) · [训练、短批和计分命令](../../../outputs/math_tutor_opd/stop_trajectory_20261212_r1/README.md)。
