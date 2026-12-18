# 数学过程模型选择导师讲解

[约定](../../../../outputs/pa_opsd/step_guard_20261216_r1/预案.md) · [对照](../../../../outputs/pa_opsd/step_guard_20261216_r1/来源对照.md) · [结果](../../../../outputs/pa_opsd/step_guard_20261216_r1/结果.md) · [审阅](../../../../outputs/pa_opsd/step_guard_20261216_r1/审阅.md)

在仓库根目录运行。依赖本机 PyTorch、NumPy、SciPy、transformers、accelerate，以及已有 .codex_tmp/skywork_prm_719b56b 和冻结的 Skywork-o1-Open-PRM-Qwen-2.5-1.5B。模型和上游校验沿用 math_tutor_opd/human_step_features.py。环境设 CUDA_VISIBLE_DEVICES=-1、HF_HUB_OFFLINE=1、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=10。CPU 运行，无在线请求。输入为 tutor_replay_20261216_r1/input01、lesson_rank_20261216_r1/pack01 及其六组已归档 7B 输出，另有 plan_bridge、math_content 既有匿名标签和官方评分回执。模型选择只读公开输入与候选正文。

下列为实验模块参数，命令前接 `python -X utf8 -u -m scripts.experiments.study_cards.step_guard.`，模块名前不留空格。按工作区规定静默启动并分开保留每一路的日志。输出根为 outputs/pa_opsd/step_guard_20261216_r1。复现实验请换全新根，修改 encode.py 与 learn.py 的 BASE，复制三份约定，保持阶段子目录名和旧数据根不变。禁止覆盖已存在目录。

```text
encode short probe02
encode full encode01
learn short short01
learn full fit01
choose edit edit01
source short extra_short01
source full extra01
source edit extra_edit01
validate short validate_short02
validate full validate02
choose dev freeze01
source dev extra_dev01
score score01
audit audit01
```

encode 校验全部输入与时间，抽取每行最后的换行词元隐藏状态和打分，保存分段和完整记录。learn 在训练内部选正则和融合权重，source 拆开三类文本的偏好。validate 使用嵌套折和同题翻转，诊断历史失败另见 diagnose.py。choose 冻结 140 人六稿和 38 人三稿的排序。score 核对身份、实际文本、评分版本和缺分后复算，audit 从隐藏状态和原文分别核对选择、分母与重采样。所有得分是旧稿的离线选择结果。未将这个选择器接入默认模型。

运行测试用 `python -m unittest discover -s tests -p test_step_guard.py`。

## 固定最后一步，换两种生成提示复核

[迁移约定](../../../../outputs/pa_opsd/step_guard_20261216_r1/自然稿迁移约定.md)在主结果已知后写入。使用相邻 plan_bridge 的具体备课与空提示四组各 140 份正文，只有纯文字的 86×4 份再做前向。不要和其他大型模型争用本机虚拟内存。按上面相同环境和模块前缀依次运行以下参数，先确认前一阶段的完成回执。

~~~text
extend short transfer_probe02
extend full transfer01
transfer freeze transfer_freeze01
transfer evaluate transfer_score01
paired_math transfer_audit01 transfer_score01
~~~

extend 只在当前进程替换样本读取函数，复用相同的冻结模型和换行位置。全部输入、步骤、摘要和前向保存在各自目录。transfer 的第一阶段写三种提示的选择、分数与引用，不读数学审核或评分。第二阶段按逐人逐文哈希接入原审核及旧提示和具体备课的已有评分，输出 review.jsonl、old.jsonl、hint.jsonl 和 results.json。paired_math 独立核对 516 份末步读数与选稿、数学标记、区间和 Content 结果，附事后 P 减 E 的同人分差。原始输出和所有失败尝试见[审阅](../../../../outputs/pa_opsd/step_guard_20261216_r1/审阅.md)。

额外的事后计算命令为同前缀的 `effects effects01 transfer_score01`。按同一题号聚合两种提示，比较最后一步和固定策略的数学选中率，并把 P/E 配对和其余人分别对 Content 总差的贡献列入 effects01/report.json。

同前缀的 `view view01` 读取冻结选择、实际回答、数学审核和旧回执生成[逐稿对照页](../../../../outputs/pa_opsd/step_guard_20261216_r1/view01/逐稿对照.html)。本地打开即可按提示和配对分差筛选。
