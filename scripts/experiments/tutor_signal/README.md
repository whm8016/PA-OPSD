# 导师首错和同人选稿

主流程已[从头复跑](../../../outputs/pa_opsd/tutor_signal_20261216_r1/reproduced.json)。主流程之后再从仓库根目录运行以下两步复算联合指标和[带冲突提醒的阅读页](../../../outputs/pa_opsd/tutor_signal_20261216_r1/view02/七稿对照.html)，将 RUN 换为本次输出目录。此处不训练或调用网络。

~~~powershell
python -X utf8 -m scripts.experiments.tutor_signal.joint_check RUN/joint01
python -X utf8 -m scripts.experiments.tutor_signal.strict_view RUN/view02
~~~

[结果与证据](../../../outputs/pa_opsd/tutor_signal_20261216_r1/结果.md) · [方法审阅](../../../outputs/pa_opsd/tutor_signal_20261216_r1/审阅.md) · [七稿交互表](../../../outputs/pa_opsd/tutor_signal_20261216_r1/view01/七稿对照.html)

2026-12-16 已完成 CPU 回放、逐轮选择复核对象、外置找错器拟合和原稿选择。各个 Python 入口已实际运行。重跑脚本按相同顺序调用，要求 D:/OPSD 的现有本机环境和离线缓存，不连接网络。每次使用空的新目录。无法通过此入口启用封存或付费评分。

~~~powershell
& ./scripts/experiments/tutor_signal/replay.ps1
python -X utf8 -m pytest -q tests/test_tutor_signal.py
~~~

依赖 Python、PyTorch、scipy、sklearn、numpy、tokenizers、safetensors、已有 .codex_tmp/directed_evidence_tokenizer_20261211 及 diagnosis_probe_deps。数据来源按脚本写明的相对路径读取。需要原有 grounded_opd、lesson_rank、tutor_handoff、tutor_patch、tutor_replay、tutor_drift、tutor_spill 归档和 data/pa_opsd/tutor_handoff_20261216。初始实验目录的三份约定随复跑复制。模型主干不在本机重新前向。

| 入口 | 输入与输出 |
|---|---|
| probe → score | 旧联合 42 的 140 人前缀及输出头。smoke01 四人，full01 逐词锁定，score01 首错、128 次平移和换 20 份稿 |
| active → check | 固定 77 份训练稿，先 pilot01 后 active01，check01 用 86 人两种原稿验收。按首事件截断监督，保存每轮查询、梯度、权重和预测 |
| transfer → compare | 同一批审核稿学有效步骤与泄答。trial01 主种子，transfer01 全量锁定后，compare01 读取另两组真实生成的盲复核 |
| pool → audit → view | pool01 七稿数据，audit01 按人检查七种决策及按题上限，view01 导出独立 HTML |

逐题数学复核按有用步骤、首错和报答案三项读取，不混入诊断或官方 Content。取最大分时按候选顺序处理平局。所有七稿比较均属事后探索。只看一批人的同文合并，重复题按当前题聚簇抽样，不把多个种子视作不同人。
