# 已终止的回复后处理研究

[中止记录](../../../outputs/pa_opsd/tutor_scope_20261216_r1/中止记录.md)。仅用固定 420/140 的公开输入和真实回复。CPU 分类头预测旧事开头结束位置，规则填入历史。监督来自文本片段，未更新导师。指标是能否去掉旧事而保留当前题步骤，不是教学质量。原运行见 outputs/pa_opsd/tutor_scope_20261216_r1。没有完整 Content 实验，不可发布为自进化结果。

本地模块入口 python -X utf8 -m scripts.experiments.tutor_scope.模块 运行目录/子目录 [模式]。在全新目录复制原有四份约定及预案，离线依次为 pack pack01，fit probe01 small，fit fit01 full，score score01，transfer trprobe01 small，transfer transfer01 full，tally tally01，prepare prep01，audit audit01。依赖 lesson_rank、tutor_switch 归档和 data/pa_opsd/tutor_scope_20261216 的人工边界。审阅者 Codex。梯度复算见 audit01，未做 GPU。judge 已关闭，content 仅适用于完整账本，不得继续本次请求。
