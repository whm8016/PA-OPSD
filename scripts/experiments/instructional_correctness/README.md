# LongTutor 教学内容正确性（IC）

### 2026 年 12 月 25 日的事实核验

[本轮结果](../../../outputs/pa_opsd/ic_v3_20261225_r1/README.md) · [本地复现与审查](../../../outputs/pa_opsd/ic_v3_20261225_r1/复现与审查.md) · [冻结的评分提示](../../../outputs/pa_opsd/ic_v3_20261225_r1/freeze01/prompts.json) · [下一版未评分的草案](v3_candidate.md)

使用 `v3_public.signed_inputs` 可在本地从 V4 的公开输入和新首答组装两个独立核验请求。该函数没有网络操作。公开数据只收 id、prediction、public 三个键。生成记录须有相同的学生题目键、预测、实际提示词元 prompt、首答 tokens、正文 content 和停止状态 stopped。给定同一人的 199 条有序历史，程序先验证可见位置、时间、词元、解码和 EOS。历史只用于核验，送出的用户消息由 `v3_input.build` 按任务取字段。对新记录不要启用旧格式兼容。

评测时固定系统消息及其摘要，用 `v3_judge.parse` 保留引文失配，用 `v3_metrics.evaluate` 和 `v3_quality` 分开汇总。数学等式和历史正误需要回到原文追查。原始 Content 单独报告。历史旧档的复核文本、行号、训练案例归类和检错示例均不得参与新样本选题与生成。以下是旧实验的入口说明。

这是单项 LLM 评分扩展。保留 LongTutor 的原四维与独立 overall。源代码不会修改官方文件、训练模型或向生成模型提供参考答案。首轮实验的运行目录是 [ic_20261221_r1](../../../outputs/pa_opsd/ic_20261221_r1/)。

## 数据与分组

固定开发集 140 人、92 个当前题号，86 人为文字题，54 人有图片占位。每名学习者每个系统只取归档首答，保留截断。原始 7B 基座是完整 JSON 协议的系统参照。M1、M2、M2u 从 420 人 SFT 后再联合训练 420 人的联合 42 起点续训，三组分别用同稿 CE、等量 CE 加前八位 KL 三倍的正向蒸馏、等量 CE 加位置等权的正向蒸馏。起点已用过开头加权。demo 和 ce 从原 420 SFT 出发，分别学习整稿、采用获批首错纠正的续写，后者只改了 13/128 份。两条路线的续训各用固定 128 人、32 步。两路线间第 46 和 136 人选取的旧题不同，各路线内部对齐实际部署提示词元、预测诊断、样本 ID。M3 无完整开发回复，未列入本次实验。

prepare.py 从 judge_bridge、main24、grounded42、paper21 和 correction22 已签名归档读取原文及逐题评分。对所有系统统一提供当前题、来自严格早于当前且排除本题号的学情卡历史、参考回复和待评首答。若旧题不在卡上，裁判不能按不可见内容臆断。见 SYSTEM 的英文原文。不同于原四维裁判，IC 额外获得题面和相关记录，不能把两种评分差异完全归于量表。未使用封存集。

## 评分和复核

IC 的 5 至 1 分对应完全正确、轻微不严谨、局部错误、关键错误、根本错误。正确提问不必给答案。缺少可核实的内容或缺少证据分别返回 null，调用失败单列。API 调用仅经过项目在本机的北邮服务。每个请求先记账，SDK 自动重试关闭，按打乱后的次序逐答独立评判，只重试无结果项。历史 Content 只复用原协议结果。等权组用 dk_teacher128.grade.execute 调用固定提交的原版评分函数。初始计划将 1000 次分为 IC 最多 852 次和 Content 最多 148 次，含失败。未经批准不得为同一任务重建目录清零计数。

原均分按四维逐人等权。IC 均分只计 1 至 5 分。并报状态计数、缺分全部按 1 或 5 分的极值界限。高分分歧定义为同一答复原四维均分至少 4 且 IC 至多 2，以有 IC 的原高分数为主要分母，同时列明所有原高分数。Spearman 系数在两项都有分的记录上计算，并列秩取平均。合并六组只作描述，同一人有六份答复。每个配对在该项双方有效的相同学习者上计算，以当前题号整簇有放回重采样 20000 次，种子 42。原 140 人、文字题和含图题分开。没有多重检验校正，不用于确证性检验。

## 运行

在 D:/OPSD 的 Windows PowerShell 设置 $env:PYTHONHASHSEED='0'。命令使用模块入口。先读已有结果，复算无需网络。

```powershell
$env:PYTHONHASHSEED='0'
$m='scripts.experiments.instructional_correctness'
$p='outputs/pa_opsd/ic_20261221_r1/prep04'
python -B -X utf8 -m "$m.analyze" $p check02
python -B -X utf8 -m "$m.review" audit $p outputs/pa_opsd/ic_20261221_r1/check02
python -B -X utf8 -m unittest discover -s tests -p test_instructional_correctness.py -v
```

新实验使用新目录。先运行 prepare，再检查 config.json、panel.jsonl、jobs.jsonl、extra.jsonl。启动正式评分前复核需求和预算。launch.py 以 CREATE_NO_WINDOW 启动计费入口，日志在同一目录。judge 的数字是该次最多新增请求。content 沿用同一个官方账本。以下命令仅供获授权的新运行，不能用于本次重新计费。

```powershell
python -B -X utf8 -m "$m.prepare" $new
python -B -X utf8 -m "$m.launch" $new judge ic01 3
python -B -X utf8 -m "$m.launch" $new judge ic02 837
python -B -X utf8 -m "$m.launch" $new content official01 148
```

analyze 的输出包括逐人 scores.jsonl、汇总 results.json、高分分歧 high_low.jsonl 和缺失记录 missing.jsonl。review blind 接收准备目录和新的输出目录，生成两套随机顺序的独立 HTML 表单。只将 A.html 和 B.html 分发给对应标注者。请保留 key.json 在分析端。表单在浏览器本地保存进度，可导出 JSON。两人各完成 840 条并核查分歧后，可运行 review agreement key.json scores.jsonl IC-A.json IC-B.json agreement.json 计算双人、各人与裁判的 Spearman、相差不超过 1 分比例及二次加权 Kappa。此流程不替代真人，也不将空表计入实验。
