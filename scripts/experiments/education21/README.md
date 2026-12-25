# 历史预测与数学经验的独立检验

本机工作目录为 D:/OPSD，运行目录在 [education21_20261220_r1](../../../outputs/pa_opsd/education21_20261220_r1/)。阶段名只可用新的目录。以下命令只演示复跑，没有自动提交远端任务或调用评分服务。

## 学生状态

```powershell
python -B -X utf8 -m scripts.experiments.education21.run fit_replay
python -B -X utf8 -m scripts.experiments.education21.verify fit_replay audit_replay
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_education21_history.py tests/test_education21_probe.py
```

[固定 128 人清单](../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json)只取 fit，核对 420 人训练池，取最初公共用户消息中的历史，未取参考话术、诊断标签或封存集。静态题目表从 [12 月 18 日交付](../../../outputs/pa_opsd/student_state_research/20261218_r1/handoff03/release/README.md)取题目层级和已有数学结构。使用固定版本的题簇，无动态更新题库。输入的 SHA-256 固定在 records.py。评测的是 2021 年 1 至 5 月之前及期间的历史事件中，落在这五个月的新题面首批作答。每月只训练此前记录，按人和题簇分折。

- [预案](../../../outputs/pa_opsd/education21_20261220_r1/预案.md)规定预测模型、权重迭代、对照与判据。历史语句中抽取倍数、转交、平均、余数、比较等弱线索。数学结构的可用率和证据不足保留为独立特征。
- fit 阶段保留 samples、rows、columns、m_*.npz、cells、forecasts、summary、teacher、trace、resamples、代码与运行日志，status 包含完成状态及哈希。每个参数文件含筛后列位置、截距、系数和对应的拟合及预测行号。全部数据均为 CPU 浮点计算。运行时应启用 Python 断言；本轮 scikit-learn 1.10 使用 C=0.5，对应 L2 正则系数 alpha=2，版本提示 C 将被弃用，本轮未受影响。
- verify 阶段从历史原文独立重取日期、题号及结果，核对折内清单和逐人样本，按模型系数回放概率与专家组合更新，另存 teacher_batches.jsonl。实际投送时建议用该文件核对三批明细，避免把最近三批合计的正确率当作每批等权的正确率。teacher.jsonl 列出总次数和最近三批汇总，不提供模型概率或个别错因。
- [结果与审阅](../../../outputs/pa_opsd/education21_20261220_r1/结果与审阅.md)说明既有方法、增量和限制。

## 7B 经验迁移

另行使用 [数学经验约定](PLAN.md)。复用首次真实的 420 SFT 卡片和草稿，标签采用现有 AI 逐句判读。核对原始 199 条历史，删除同刻、错误位置的同题引用，卡中每条引用必须为本人原史内的严格早期原文。生成三组均去掉索引和强制回顾；有完整的预测诊断、策略和学情。不给任何同人评价、金标、答案或专家草稿。禁止将本地的 pool.jsonl、manifest.jsonl、training.jsonl 和盲读索引送给被测模型。

```python
from scripts.experiments.education21.probe import OUT, package, verify
package(OUT / "smoke_new", True)
# 由统一的北邮调度器将 payload 送至独立运行目录，命令为 python gpu.py MODEL PARENT。先回传核验。
verify(OUT / "smoke_new")
package(OUT / "probe_new", False)
# 相同流程运行并取回 result 后才可验证。
verify(OUT / "probe_new")
```

生成复用固定散列的 [旧三组推理实现](../tutor_admission20/gpu.py)。打包过程只调整总人数、末批人数和新增词元断言，原文件不变。冻结 snapshot，全程不建优化器，采样关闭，三臂同批同左填充宽度，生成上限 192 词元。技术短批 12 人，随后完整 128 人。训练和开发评测均为零。收件核查绑定权重、代码、原卡与人号、分词后的完整输入、返回词元和停止条件，强制未触发三稿、首批重载逐词一致。training.jsonl 每人含 sample_id、teacher 三组双消息和两个等长尾注；必须通过准入后才考虑复用。

```powershell
python -B -X utf8 -m scripts.experiments.education21.blind prepare probe_new deck_new
python -B -X utf8 -m scripts.experiments.education21.blind show deck_new 1 8
# 每次查看一批后，将判读以 UTF-8 文本通过标准输入传入，按盲号依次填写“盲号 代码 理由”。
python -B -X utf8 -m scripts.experiments.education21.blind mark deck_new 1 8
# 128 人全部判读完毕才可解盲统计。
python -B -X utf8 -m scripts.experiments.education21.blind score probe_new deck_new reading_new
```

逐人去重，在同一人中用内容散列排列。首列 E 表示明确数学错误，P 表示有正确可执行步骤且无代答，U 表示图示等不足以判定或空输出，N 表示其他。另加 A 标记直接报答案，F 标记虚构个人方法或错因，H 标记与学情卡冲突或无依据的具体历史。F 或 H 任一记为编造。仅有泛泛鼓励、常识性提示、未说学生做过的解法均不计 F 或 H。当下自称模型出错也不能推断孩子犯过相同错误。参考编号按明确标记自动核查。读取顺序、盲号、去重内容和锁定标签保留，内容可能暴露方法风格。仅为 AI 审阅，不是官方 Content 评分。
