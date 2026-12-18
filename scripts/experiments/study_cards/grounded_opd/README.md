# 学情证据与监督信号冲突时的在线自蒸馏

## 2026-12-17　去掉示范后，教师的监督方向如何变化

[方案](../../../../outputs/pa_opsd/privilege_conflict_20261217_r1/README.md) · [命令、输入与回传](../../../../outputs/pa_opsd/privilege_conflict_20261217_r1/运行说明.md) · [2026 年论文和公式](../../../../outputs/pa_opsd/privilege_conflict_20261217_r1/方法与2026论文.md)。conflict.py 在每条当前学生草稿上读取冻结教师的带示范和去示范分布，conflict_loss.py 实现最小混合、循环错位与位置权重，replicate_conflict.py 复用相同训练函数追加种子 2718。基于 grounded_opd_bupt_20261215_r1/panel01，固定 420 人、每步 4 人、105 步，开发 140 人只看公开卡片。训练、上游 Content 初评和离线配对由归档中的 pipeline.py、score_queue.py、analysis.py 分开执行。本地回归见 tests/test_grounded_conflict_1217.py。

本实验检验训练示范中引用的历史成绩缺少学情卡支持时，直接模仿该句是否妨碍准确的教学反馈。对照和处理均使用真实标注与在线学生草稿。所有输出见[预先约定与运行目录](../../../../outputs/pa_opsd/grounded_opd_bupt_20261215_r1/README.md)。

## 正误证据与换序训练

2026-12-16 的 [训练包与命令](../../../../outputs/pa_opsd/evidence_align_20261216_r1/README.md) 和[结果](../../../../outputs/pa_opsd/evidence_align_20261216_r1/结果.md)。align.py 核对可见证据并修订训练正文，train_views.py 从固定 SFT 开始两次 CE 与一次在线 KL 更新。record_readout.py 定义正误交叉，probe_views.py 回放原卡并生成倒序回复，open_ids.py 从完整卡开放接写题号。fallback.py 为可选回退规则，未设为默认。原训练包、模型和入口保留。

## 方法来源与范围

- [GKD，ICLR 2024](https://arxiv.org/abs/2306.13649) 研究在学生生成的前缀上获得教师反馈。本实验同时保留人工标注回复的交叉熵，未把联合损失称为原论文的精确复现。
- [OPSD，ICML 2026](https://arxiv.org/abs/2601.18734) 和[原始训练器](https://github.com/siyan-zhao/OPSD/blob/ae7d2519e94920c4eb6206c0c26de46d9c50abae/opsd_trainer.py#L633-L736) 使用不同提示下的同一学生序列。已在本仓库 origin/main 的该提交核查提示长度、教师冻结分支与因果移位。这里冻结的是 SFT 后的独立 LoRA 快照。实际前向实现见 ../content_opsd.py 和 ../plan_a/warm.py。
- [SDFT](https://arxiv.org/abs/2601.19897) 使用示范条件教师。本实验只将经过筛选的真实教学示范放进教师上下文。选择训练信息的条件是能否由学生部署时可见的历史记录支持。
- [AlignOPSD](https://arxiv.org/abs/2609.33391) 讨论按决策单元匹配监督，[RetireOPD](https://arxiv.org/abs/2609.20784) 研究何时停止教师指导，[PW-OPSD](https://arxiv.org/abs/2605.21606) 研究位置加权。这些是相关工作，未引入兄弟轨迹、奖励训练或自适应退出，也未把固定开头加权冒充位置递增策略。资料检索参考 [Awesome OPD](https://github.com/china10s/awesome-opd) 及本机 .codex_tmp/mentor_opd_papers_20261210 下的论文原文。

## 训练

以仓库根目录执行，先阅读本轮目录 README。脚本不自动启动 GPU，也不调用裁判。使用新输出目录保留每次运行。当前北邮固定数据包内可按以下命令运行，父目录需有 matched420_bupt_20261215_r1 的第一阶段适配器。run.sh 使用北邮已校验的基座和虚拟环境。

~~~bash
bash run.sh route smoke
bash run.sh uniform smoke
# 分别回传并通过 verify.py 和 audit.py 后正式运行
bash run.sh route formal
bash run.sh uniform formal
~~~

可运行 python -m pytest -q tests/test_grounded_opd.py tests/test_warm420.py tests/test_matched420.py tests/test_plan_a_feedback.py。上游输入由 plan_a.train.load 校验，panel.py 逐人合并同 ID、同预测、同公共聊天记录的两份训练清单。run.py 执行训练，生成复用 plan_a.train.export。预测诊断来自外置分类器，训练不直接优化诊断。

设标注正文和结束符共 N 个词元，m 为保留掩码，K 为学生草稿上的前向 KL 加权均值。每条损失等于 sum(m_i CE_i)/(2N) + (1 − sum(m_i)/(2N)) K，再对四条等权平均。前八个在线位置的 KL 权重为 3，其余为 1。两组的示范条件、学生输入和优化设置相同。uniform 的掩码恒为 1，route 对包含不可核验成功记录的方括号异题引用的句子置零。掩码按词元与字符区间重叠计算。没有逐词强制对齐标注和在线草稿。只消除这些标注位置的直接交叉熵，后续标注位置仍能读到前缀。规则不能识别所有无题号的失实陈述，也可能屏蔽合理的错题回顾。

正式评测沿用 LongTutor Content 固定协议。训练日志、每词梯度、配置、预测、账本和配对在本轮输出目录。历史引用只作辅助核查。使用同一开发集多次迭代，结论需独立验证。

## 第二阶段复验与位置干预

2026-12-16。[预先记录](../../../../outputs/pa_opsd/grounded_replication_20261216_r1/README.md) · [命令和审阅](../../../../outputs/pa_opsd/grounded_replication_20261216_r1/复现.md) · [结果](../../../../outputs/pa_opsd/grounded_replication_20261216_r1/结果.md)。replicate.py 沿用 run.step 与 plan_a.train.step。原联合组作探索参照。joint314、sft314 在相同重排下比较，joint2718、sft2718 做额外离线复核，nodemo42、fixed42 检查教师示范与采样策略。fixed42 的策略是冻结第一轮 SFT，只在生成草稿时切换。首次短批因未透传学生前向调用在更新前退出。修复入口在本目录，首轮归档保留原源码及失败日志。所有新增 Content 请求上限均已用完。

order.py 只对可见记录中同时有正确异题和仅错异题的卡片交换两条真实记录。order_readout.py 加载两份 314 权重，冻结全部参数，按 4 人短批和 140 人正式读出。公开输入内容、推理参数、校验、归档和离线复算见[换序目录](../../../../outputs/pa_opsd/grounded_order_20261216_r1/)。回归测试可追加 tests/test_grounded_replication.py。

## 学情记录随机换序与同前缀一致性

2026-12-16 的 consistency.py 和 order_augment.py 按真实历史条目重排，保留首轮 SFT 起点与冻结教师。sft、joint、paired、consistent 各有 314 和 2718 两个种子。order_prefix.py 仅做同一真实开头下的冻结前向。见[输入输出、训练命令和预登记](../../../../outputs/pa_opsd/order_consistency_20261216_r1/README.md)、[复核与复算](../../../../outputs/pa_opsd/order_consistency_20261216_r1/审阅.md)、[完整结果](../../../../outputs/pa_opsd/order_consistency_20261216_r1/结果.md)。8 组均已完成，新增研判请求额度已用完。测试用 python -m pytest tests/test_order_consistency_1216.py -q。
