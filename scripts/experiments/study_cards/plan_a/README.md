# 方案 A 的教学反馈训练

2026-12-15。原训练包与本次实际运行有差异。GRPO 已替换为通过真实短批的第四版。[正式结果](../../../../outputs/pa_opsd/plan_a_55053_20261215_r1/结果.md) · [修订证据](../../../../outputs/pa_opsd/plan_a_55053_20261215_r1/奖励审阅.md)。对应[主稿](../../../../docs/开题报告_最终版_训练对照增补_20261215.docx)的反馈生成部分。[本地数据](../../../../outputs/pa_opsd/plan_a_20261215_r1/inputs/) · [核验](../../../../outputs/pa_opsd/plan_a_20261215_r1/token_check.json) · [方法审阅](../../../../outputs/pa_opsd/plan_a_20261215_r1/审阅.md)

## 研究问题与数据

在固定预测诊断和策略时，哪种训练方式能让学生模型写出更有帮助的下一步？每个方法从同一 Qwen2.5-7B-Instruct 起步。面向孩子只生成反馈，诊断、策略、学情卡由外部提供，不更新分类器。基座、在线 42、在线 314、固定采样 42 沿用 [12 月 13 日的结果](../../../../outputs/pa_opsd/bridge_opd_20261213_r3/结果.md)。不重复训练。历史结果只能解释原学情卡协议下的开发集表现。

| 入口参数 | 学生可见 | 训练监督 | 预算 |
| --- | --- | --- | --- |
| sft | 固定公开输入 | 原始 Gold 的 content 正文和 EOS，逐回复平均交叉熵 | 128 人，32 步 |
| vanilla | 同上 | 冻结教师额外看同题数学切入点和通用表达约束 | 128 人，32 步 |
| grpo | 同上 | 同题 4 条完整候选的组内相对奖励，冻结参考模型约束偏离 | 128 人，512 条候选，最多 32 步 |
| epi、fixed | 同上 | 原教师还获得旧题选择、关系或克制引用提示。fixed 关闭适配器采样 | 仅复现 |
| epi420 | 另取原第一阶段 420 人的同协议公开输入 | 同一在线教育特权蒸馏框架 | 420 人，105 步 |

三种蒸馏入口复用 bridge_opd 的采样与损失。教师和学生分别读不同提示及相同的真实回复前缀，在下一词分布上计算 KL(教师‖学生)，前 8 位权重 3，其余 1，按每条权重和归一。训练采样 64 token，温度 0.8，top-p 0.95。普通组也看公开历史，但未额外指定旧题、联系或固定开场。因此该对照检验整套教育提示的效果，不能单独归因于某条联系。数学切入点未必包含完整标准解。

128 条按原顺序，420 条按种子 42 单独打乱。每组独立从零有效 LoRA 起步，NF4，秩 8，alpha 16，训练 dropout 0，初始种子 42，默认采样种子 42。每 4 条记录一次更新，一轮。AdamW 不加权重衰减，梯度裁剪 1，SFT 和蒸馏学习率 5e-5，GRPO 用 5e-6。GRPO 需要多次采样，SFT 使用原标注全长。对齐的是学生记录和部署条件，计算量有差异。

## GRPO 奖励如何工作

1. 当前学生只读公开输入，每名学生独立采样 4 份中文回复。温度 1，全分布抽样，关闭 top-k、核采样截断和重复惩罚。保留每个采样 token 的原概率、EOS 与截断状态。训练上限为 256 个词元，部署为 192。排除截断候选，正常结束但空白的候选记零。
2. 关闭 LoRA，冻结的同一 7B 基座读取公开输入、与普通 OPSD 相同的数学切入点、同一条记录的训练标注回复和候选。它看不到 EPI 额外指定的关系、开发参考或 DK 结果。每份完整候选一次批量前向，分五个独立问题。对下一词 1 至 5 的 logits 归一化并计算映射到 0 至 1 的期望，另存五项全词表概率之和。
3. H 衡量历史使用是否有依据且相关。没有合适旧题时，直接引导当前题可以通过。S 衡量是否匹配策略并给出能执行的具体一步。C 衡量逻辑衔接和表达。D 衡量对小学生是否简明易懂。V 同时检查数学正确、保留思考空间、未虚构历史或图形细节，以及有实际引导。R = V × (H + S + C + D) / 4。V 是软约束，本地模型可能看错。明确违反整数除数与余数约束、简单整数等式或部分同单位速度算式的候选直接记零。没有按开头、题号、问号或长度加分的规则。
4. 同组至少有两份结束且至少一份有效性达到 0.5 才比较，否则跳过。对参与比较的回复，A = (R − 组均值) / max(组内总体标准差, 0.05)。标准差下限抑制近似同分时的噪声放大。全同分组零贡献，不补抽。整批无有效组时跳过更新并记账。四条都差时，组内相对优势仍可能鼓励其中较少出错的一条，盲审应查这种情况。
5. 对每一回复，用采样时旧概率与更新前重算的概率构成比值 r = 当前概率 / 采样概率。最小化逐 token 的 −min(rA, clip(r,0.8,1.2)A) + 0.02 KL(当前策略‖冻结基座)。KL 在同一公开前缀上使用完整词表。每条先按实际长度平均，再按组和批平均。一次采样仅用一轮，因此比值应接近 1，裁剪通常不活跃。检查 ratio_mean、clip_fraction 以发现采样与重算偏差。每个词共享整段优势，无法精准指认哪个词出错。
6. 每次复现先做零更新检查。打开 blind.md 独立标出每组最有用的回复、数学错误、假历史、报答案与空话，再看 ranking.json。记录首选一致组数、明显错误反排、近同分组数、截断和五档概率质量。若错误排在可用引导之前、主要按字数或套话排序、普遍同分或只在判断是否截断，暂停并修订。四题只排查明显故障，不能证明裁判有效。训练奖励没有 DK 调用，最终教学质量仍需同协议独立评价。

## 本机复现准备

在仓库根目录执行，输出目录必须全新。原始 panel、训练包、折外路由、历史开发预测和数据源的路径及哈希见 prepare.py。训练数据按用途分文件。review420.jsonl 仅供本机查看。新增数学联系见 [题对表](../../../../data/pa_opsd/plan_a_links.tsv)。归档只含运行依赖、输入及基座验证凭据摘要，不含基座、裁判密钥或封存集。

```powershell
$module = "scripts.experiments.study_cards.plan_a"
$out = "outputs/pa_opsd/plan_a_20261215_r2"
python -m "$module.prepare" "$out/inputs"
python -m "$module.audit" "$out/inputs" "$tokenizer" "$out/token_check.json"
python -m "$module.bundle" "$out/inputs" "$out/train.tgz"
python -m pytest -q tests/test_plan_a_feedback.py
```

$tokenizer 指向已核对的本地 Qwen2.5-7B-Instruct 分词器目录。输入变更会被 PIN 拒绝，修改数据时须另立版本并重新审阅。

## 后续 GPU 命令备查

以下是复现命令。仅在用户安排开机后，在全新运行目录解包 train.tgz，使用已有北邮 Python 环境。MODEL 指向已核验的基座。各阶段单独运行和审阅，不要将命令串成自动队列。

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
module=scripts.experiments.study_cards.plan_a.train
common=(--inputs inputs --pin pin --model "$MODEL")
python -m "$module" "${common[@]}" --arm grpo --mode probe --out grpo_probe
```

零更新检查仅用训练集前 4 条。完成盲审且无明显反排后，才将核验结论写入审阅记录并使用下列短批入口。

```bash
python -m "$module" "${common[@]}" --arm grpo --mode smoke --previous grpo_probe --reward-reviewed --out grpo_smoke
```

其他组用下列短批入口。arm 对应 sft、vanilla 或 epi420。

```bash
arm=sft
python -m "$module" "${common[@]}" --arm "$arm" --mode smoke --out "${arm}_smoke"
```

短批只做 1 次真实更新，核对直接梯度、参数差、冻结前向、重载和 4 条公开部署回复后，再选择同组正式入口。正式从原基座重新初始化。previous 仅校验回执，不加载短批权重。

```bash
python -m "$module" "${common[@]}" --arm "$arm" --mode formal --previous "${arm}_smoke" --out "${arm}_formal"
```

输出包括 config.json、rollouts.jsonl、steps.jsonl、adapter、receipt.json、generate/config.json 和 generate/responses.jsonl。所有组在同序 140 条开发集贪心输出，批量 4，上限 192，保留失败与空白。固定预测诊断不作为学生训练收益。Content 单项评分另行授权，保留 LongTutor 原量表、同版 DK、逐题原文与分母，不能称为端到端 Overall。
