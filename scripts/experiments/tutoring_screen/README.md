# 教育数据集开发集初筛

## 冻结家教模型生成下一句

在仓库根目录先运行下面的命令锁定样本。每库按样本 ID 的固定哈希顺序，从已有开发集配对中选 4 个不同题组的非空学生发言。输入保留说话者、题面或课题、已经发生的对话，MathDial 另含学生初始错解。同库循环置换产生错配笔记。

```console
python -m scripts.experiments.tutoring_screen.generate prepare --per-dataset 4 --out outputs/tutoring_screen/new_cases
python -m scripts.experiments.tutoring_screen.generate run --cases outputs/tutoring_screen/new_cases/cases.json --model /path/to/model --device cuda --out outputs/tutoring_screen/new_generation
```

已有本地服务时可加 `--server http://127.0.0.1:PORT`，并把 `--model` 设为该服务的模型名。三个条件使用同一模型、同一公开前缀和最多 80 个回复 token。笔记由同一模型根据公开信息生成，预算为 40 个 token。三组分别直接回复、读本题笔记、读异题笔记。后两组计算预算相同。跨题置换同时改变题目相关性与学生状态相关性。

`calls.jsonl` 保存每次提示、输出及停止原因。`scores.json` 将生成回复分别与本轮参考回复及固定干扰回复计算词级最长公共子序列 F1，对照两种相似度，只衡量词面匹配。空回复留在分母并计零分。`blind.json` 包含匿名候选与公开历史，映射单存 `blind_key.json`。SocraTeach 小样本源自作者训练材料，使用已在 SocraTeach 上微调的检查点时应作为域内排查。MathDial 与 SocraTeach 还可能共享基础数学题。正式教学质量需另行评审。

在仓库根目录运行。Python 3.11.16，numpy 1.26.4，scipy 1.17.1，scikit-learn 1.9.1。每次指定新的输出目录。

```console
python -m scripts.experiments.tutoring_screen.run --out outputs/tutoring_screen/new_screen
python -m scripts.experiments.tutoring_screen.reply_pairs --dataset socrateach --out outputs/tutoring_screen/new_socra_pairs
```

第二条命令支持 mathdial、bridge、socrateach。run 读取 MathDial 固定训练与开发清单、Bridge train/validation、SocraTeach single 标记为原题 train 的记录。SocraTeach 按题干哈希取约五分之一做开发，只从原始系统提示取题面。Bridge 移除与开发会话重叠或完整输入重复的训练记录，非标准自由文本策略折入官方 other。公开输入由题目或主题、已有师生对话和学生当轮组成。MathDial 也含最初错解。两条入口均不调用外部裁判。

run 输出训练索引、逐条公开读出和 scores.json。词表和 IDF 只用训练侧，按词与符号的一、二元组建索引。对照全前缀、单独最近学生发言、两个独立归一化视图等权拼接。检索对 15 个近邻按相似度投票，线性对照为反频率类别加权的逻辑回归。Macro-F1 在完整开发集有支持的类上平均，标签顺序和原始混淆矩阵在结果中。

reply_pairs 用本数据集训练回复拟合 IDF。在开发集中，每条查询按确定性哈希选一条不同标注、不同当前学生话、不同回复的替代。SocraTeach 匹配完全相同的旧历史；MathDial 匹配同题不同原始对话；Bridge 匹配同课题不同会话。真实对应回复和替代回复得到相同的评分处理。两者余弦差在 1e-12 以内计半分。contrast 按当前学生发言与候选的相似度减去旧前文相似度的一半。输出 pairs.jsonl 记录两条样本索引与逐题分差，scores.json 记录全部有效分母、并列和结果。区间固定候选并按题或会话配对重采样 2,000 次，种子 20261211。

两套入口已在 CPU 跑通。训练过的语言模型在这些协议上的能力和教学回复质量仍需独立验证。[三库结果](../../../outputs/tutoring_screen/dev_20261211_r3/结果.md)
