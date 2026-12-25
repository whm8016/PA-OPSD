# 从一次错误预测后续同标签新题表现

后续已完成 [直接训练与正文复核](../../../../outputs/pa_opsd/error_followup_20261218_r1/首轮状态训练与正文证据.md)，含 direct.py、audit_direct.py 的命令、输入输出、监督和边界。下文 pilot.py 和 verify.py 仅描述训练前的基线。

**2026-12-18 口径修订**　下文旧试验的“末级标签”指按序展平去重后的最后一项。不能据此认定同叶或同操作。[知识路径审计与后续设计](../../../../docs/LongTutor_研究设计_20261218/从题库知识路径到学生状态.md) 给出真实反例。旧结果不覆盖。

### 题库目录与已配样本核查

在项目根目录执行 `python -B -X utf8 scripts/experiments/study_cards/error_followup/routes.py routes02` 复现，换新名称。输入为 LongTutor 与 XES3G5M 静态目录、原训练池及公开题表、已有人工结构、pilot01 原样本，SHA-256 见 [config.json](../../../../outputs/pa_opsd/error_followup_20261218_r1/routes01/config.json)。输出 items.jsonl、edges.jsonl、samples.jsonl 和 metrics.json。未读封存轨迹，未重选后续题，无参数更新。由本 session 的 Codex 自审，验题号、题干、知识路径、旧标签重建、时序和配对分母。工作簿用配有 @oai/artifact-tool 的 Node 执行 `node workbook.mjs outputs/pa_opsd/error_followup_20261218_r1/routes02 .codex_tmp`。五页重开核对首列、行数及抽样单元格，检查 XML、筛选和冻结行。题目语义和图形尚未全量人工复核。

### 旧分数探索

2026-12-18，独立 CPU 探索。复用 [step_state](../step_state/) 的 inventory01 与 budget01，输入清单和 SHA-256 见 [配置](../../../../outputs/pa_opsd/error_followup_20261218_r1/pilot01/config.json)。限定原 420 人训练池，固定五折已有预测，未使用二阶段、开发或封存。无模型更新、外部服务或语义评分。

在 D:/OPSD 下复跑须换新目录名。

```powershell
python -B -X utf8 scripts/experiments/study_cards/error_followup/pilot.py pilot02
python -B -X utf8 scripts/experiments/study_cards/error_followup/verify.py pilot02 verify03
```

入口 pilot.py 取 2021 年 1–5 月首次做各题的折外预测。每人每个末级标签取窗口内首个符合条件的错题。查严格更晚、同末级标签、该人从未见过此题簇的首个批次。同刻多候选按数字题号、事件号取最小，不看其正误。同一时刻全部先判定再更新。不同标签可同属一簇。无后续记录保留，仅在有结果时计 AUC。时间间隔分层按已选首个后续事件，未跳过较早事件重找。输出 samples.jsonl 保留逐例起点、原风险分数、后续题和结果。风险取原题作答前模型预计错误概率，已知本题出错只用于定义队列。模型没有接收后续题干和答题反馈。勿将这个分数当作校准后的后续再错概率。

verify.py 直接按人扫描最早题簇时间，重建匹配并逐对计分。每人跨标签的后续错、对配对，错者风险分高记 1，相等记 0.5，先人内平均再等人平均。只在两种结果都有的人中有定义。按人配对重采样 10,000 次，种子 1218。输出 metrics.json 的数组依次为均值、95% 区间下限与上限。区间固定已有预测，不含模型重训与跨人题簇依赖。人内不同标签可能出现在不同日期，也可能对应难度不同的后续题，不能直接解释为同一时点的最优教学排序。

自审由本 session 的 Codex 完成。核对输入 83,580 条、49,096 份预测的学生、题号、时刻、正误、折号，训练与留出人员互斥。沿用上游月度预测和历史边界，未重训。verify01 在不同标签同簇同刻的情况下先写入已见题簇，断言失败，目录保留。verify02 改用簇首次时间，逐例重建 7,144 个起点，复算人内 AUC 与 pilot01 一致，原结果未改。梯度、LoRA 更新、教师冻结与生成评分均不适用。后续专用模型尚未训练。

[研究计划与实测](../../../../docs/LongTutor_研究设计_20261218/错题之后的学生状态.md)

2026 年 12 月 18 日起，已有先问和先提示生成、逐词核验、隐藏条件审阅及本轮唯一的 Content 账本由[第二路接管](../../pedagogical_planning/README.md)。[结果目录](../../../../outputs/pa_opsd/error_followup_20261218_r1/)保留这里的入口和当次快照。新 Harness 独立存放。


## 本轮先问与先提示已结束

[正式结果及审计](../../../../outputs/pa_opsd/error_followup_20261218_r1/正式结果.md) · [同题三稿](../../../../outputs/pa_opsd/error_followup_20261218_r1/decision_explorer02/同题三稿.html) · [开发集分母与区间](../../../../outputs/pa_opsd/error_followup_20261218_r1/decision_tables02/全分母对照表.md)

第三次训练池试跑逐词通过，隐藏开场后 8/12 对满足首决定分离。开发 140 人全部保留，有 88/140 对达到目标。按冻结规则选本人稿仍低于原部署。固定版本 LongTutor 单项 Content 共尝试 420 次，415 份有效，5 份缺失，重复请求 0。授权额度已用尽，复核只能离线使用保存的结果。无需也不得重开账本。新试验的引用和数学检查在 [pedagogical_planning](../../pedagogical_planning/) 独立执行。
