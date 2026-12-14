# MathDial 单轮纠错辅导的在策略动作蒸馏

学生用题干、最初错解和当前发言以前及当下的对话判断下一步怎样教。程序先生成最多 40 token 的私有判断，再将其作为文本放入动作选择提示。部署按四个合法动作 token 的模型概率选一项，再据此自由生成最多 80 token 的教师回复。历史教师发言已去掉动作标签。此协议测量四选一动作读出与自由话术。

## 数据与首轮探针

从仓库根目录运行。Windows 本地已备好 `outputs/mathdial_opd/prep_20261211_r2`。重新准备时指定新目录。

```bash
python -m scripts.experiments.mathdial_opd.data --out outputs/mathdial_opd/new_prep
```

发布训练折划分出独立的训练题、探针题和开发题。原版测试折留封。保留发言角色可解析、紧接学生发言并有动作标签的教师回合。开发集保留缺少教师备注的题；训练和探针只使用有备注的题。100 题盲评来自固定开发集。该版本的解析排除、样本 ID、划分哈希和四类计数均随准备目录归档。

在北邮共享目录解包后，在包的根目录执行以下命令。每次运行使用新输出目录。教师与学生基座共用已登记的 Qwen2.5-7B-Instruct 快照。先核对实例、基座、环境版本、显存与输出空间。

```bash
PY="$HOME/opsd-bupt/venv-v3-image-torch/bin/python"
MODEL="$HOME/opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
DATA=outputs/mathdial_opd/prep_20261211_r2
"$PY" -m scripts.experiments.mathdial_opd.run probe --model "$MODEL" --data "$DATA" --out runs/probe01
"$PY" -m scripts.experiments.mathdial_opd.score --probe --truth "$DATA/probe.jsonl" --run runs/probe01 --out runs/probe01/score.json
```

首轮探针共 128 个回合，每类 32 个。裸基座在公开输入生成一次判断，三种教师条件共享同一判断。正确条件额外见参考解和本题困惑，错置条件保留同一参考解、更换为不同题备注。报告真人动作平均概率、Macro-F1、改对与改错数及按题配对区间。另可加 `--subset "$DATA/public_evidence_ids.json"`，单看人工预查的五个公开证据例。该便利子集只作解释。若正确条件的金标平均概率及 Macro-F1 未同时超过公开与错置条件，先分析逐题结果；进入正式训练需有可重复的教师优势。

## 短批与正式训练

先用 8 回合验证真实 7B 的公共 SFT 起点和动作更新，核对逐题非零梯度、LoRA 哈希变化、基座哈希一致、公开生成和计分。以下示例使用独立目录。所有阶段默认贪心解码、逐回合一次优化器更新、学习率 2e-5、LoRA rank 8、q/v 投影、无权重衰减。小模型证据见运行留痕。

```bash
"$PY" -m scripts.experiments.mathdial_opd.run sft --model "$MODEL" --data "$DATA" --limit 8 --out runs/short_sft
"$PY" -m scripts.experiments.mathdial_opd.run D --anchor runs/short_sft/adapter --model "$MODEL" --data "$DATA" --limit 8 --out runs/short_D
"$PY" -m scripts.experiments.mathdial_opd.run eval --anchor runs/short_D/adapter --model "$MODEL" --data "$DATA" --limit 8 --out runs/short_eval_D
"$PY" -m scripts.experiments.mathdial_opd.score --run runs/short_eval_D --truth "$DATA/dev.jsonl" --limit 8 --out runs/short_eval_D/score.json
```

正式实验去掉 `--limit`，从裸基座新建 1,024 回合的共同 SFT 适配器。共同起点同时学习人工动作 CE 和真人下一句回复 CE。回复只监督回复及 EOS，最多 96 token，按有效目标 token 均值归约。随后用共同起点重新前向检查教师信号，命令为 `run probe --anchor runs/sft/adapter` 配同一模型、数据和新目录。三种教师读出均关闭学生适配器。

| 入口 | 判断前缀来源 | 后续直接监督 |
| --- | --- | --- |
| A | 共同 SFT 起点 | 公开读出，更新 0 次 |
| B | 当前学生 | 四选一真人动作 CE |
| C | 开始更新前一次性缓存的共同起点 | 固定基座教师动作 KL |
| D | 每步用当前学生重新生成 | 同一固定基座教师动作 KL |

B/C/D 使用相同的训练清单、种子和随机顺序。在动作前一个位置取四个字母的 logits，以 float32 在四类内归一化。KL 方向为教师到学生，在四类上求和。教师在 no-grad 下禁用适配器。判断文本无直接金标损失。每个 run 的 `config.json`、`start.json`、`rows.jsonl`、`status.json` 分别保存参数、起点哈希与样本顺序、逐题输出及更新、最终状态与哈希。中断和失败目录保留。

## 评测与决策

对 B/C/D 各用 `run eval --anchor <训练目录>/adapter` 在全开发集读出；A 用 `run A` 及共同适配器。各次读出命令都指定同一模型、数据及新目录。配对计分用 `score --run <D读出目录> --baseline <B或C读出目录> --truth <dev.jsonl> --out <新文件>`。混淆矩阵固定为四行五列，末列为无效。每道题的多个回合一起参加 bootstrap。D 相对 B 至少 +3 个 Macro-F1 点且高于 C 触发两个追加种子的复核。首轮种子 20261211，复核采用 20261212 和 20261213。每个种子重建公共起点，各组共享当次种子。

`python -m scripts.experiments.mathdial_opd.blind --data "$DATA" --run-b <B读出目录> --run-d <D读出目录> --out <新目录>` 导出 100 个预定回合的匿名对照。仅给评审者 `review.jsonl`，逐项填 left/right/tie；空回复保留。评价能否回应当前错误、给出可执行的下一步、避免过早给答案。后续 Bridge 真实对话验证单列。当前本地运行只验证链路，7B 效果尚待真机。
