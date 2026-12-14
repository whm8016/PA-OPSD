# Bridge 下一步教学策略的两次选择

学生根据课题和到当前学生发言为止的对话输出两个策略字母，先给暂定策略，再给最终选择。训练期冻结教师额外看当前专家的直接回复 `c_r_`。策略金标来自 `z_what`，自由文本映射为 other。基座使用 [google/flan-t5-small](https://huggingface.co/google/flan-t5-small)，本次固定提交和五个文件的 SHA-256 见运行配置。模型目录需同时包含 source.json，其 model、revision 和 files 字段记录模型名、版本与各文件哈希。

在仓库根目录运行。准备命令依赖 scikit-learn，训练依赖 PyTorch 和 Transformers。输入只读 Bridge train/validation，复用项目既有的会话隔离。每次运行指定新输出目录。

```console
python -m scripts.experiments.bridge_flan.run --prepare outputs/bridge_flan/new_prep/inputs.json
python -m scripts.experiments.bridge_flan.run --data outputs/bridge_flan/new_prep/inputs.json --model .codex_tmp/bridge_flan_small --out outputs/bridge_flan/new_run
python -m scripts.experiments.bridge_flan.score outputs/bridge_flan/new_run outputs/bridge_flan/new_prep/inputs.json
```

公共输入保留最近 256 个 token，教师再加至多 128 个专家回复 token，两边共用动作菜单。冻结 FLAN 编码器、解码器及原词表输出头，在原 11 个字母 logits 上叠加一个可训练线性投影。投影输入是归一化的最后解码隐状态。由于基座冻结，首字母位置与全部 11 种首字母后续位置的隐状态可提前精确计算。菜单固定 A–K。记录中没有使用原导师回复、专家后续对话、专家错因或意图作为学生输入。

训练共三个种子。每个种子先在共同起点集训练 12 轮，两个输出位置都学习同一专家策略，对公开/特权视图的四项交叉熵取均值。训练头复制成冻结教师与可更新学生。三个继续训练组使用同序、相同随机数、batch 16、3 轮、Adam 学习率 0.015。金标组直接监督学生在自产草稿后的最终选择；固定策略组按冻结起点采样第一字母，当前策略组按即时学生采样第一字母。两个 KL 组仅在第二个位置用同一草稿计算 KL(教师||学生)，按批平均。首字母采样不反传，两个位置共享投影。评测时连续两次贪心选字母，学生全程只读公开文本。

steps.jsonl 保存每批样本 ID、草稿、梯度范数与损失。各随机种子保存共同起点、三组最终参数和逐条公开预测，scores.json 保存均分、各类支持数、逐种子混淆矩阵与按会话配对重采样区间。主指标只平均开发集有样本的十类，各次读出允许全部十一种策略。固定候选线性实验与这条语言模型实验有不同内部训练切分，分数只在各自实验中作方法比较。
