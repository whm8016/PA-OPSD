# 步骤错误与迁移困难的二分类复核

[预案](../../../../../outputs/pa_opsd/harness_novelty_20261216_r1/预案.md) · [结果与审阅](../../../../../outputs/pa_opsd/harness_novelty_20261216_r1/结果.md)。只在原 Harness 输出步骤错误或迁移困难时做二选一，其余保持。未修改正式写作入口。

在 D:/OPSD 根目录使用本机 Python，NumPy、SciPy、scikit-learn、joblib 及上一层 Harness 依赖。下列各行是模块与参数，命令前加 `python -X utf8 -u -m scripts.experiments.study_cards.harness.novelty.`，模块名紧随点号。Windows 隐藏运行，单线程 BLAS，分别存日志。复跑先在 pack.py 将 BASE 指向全新同级目录并复制预案。保留固定折和以下子路径。

~~~text
pack input01
fit short short01
fit full fit01
score eval02
~~~

输入为 gold_evidence_first/inputs_v1 中的训练、stage、开发提示及旧 Harness 的公开预测和固定分折。pack 对两条公开消息重建特征，核对严格历史索引。fit 只读训练答案中的四类标签，先写模型、训练区间预测和两个面板的冻结预测。score 接入 stage 与 dev 参考，输出 280 行及两套混淆矩阵。可独立调用 replay.predict(model, p, baseline)，model 从可信的 fit01/model.joblib 读取，p 只需 sample_id 和前两条公开消息，baseline 为已发布 Harness 分类。输出各实验条件下的类别，base 是题面与历史统计对照，combined 为加近邻的主比较。原批次的 `replay replay01` 还核对首次统计同名错误，依赖原 eval01 的历史文件。测试用 `python -m unittest discover -s tests -p test_harness_novelty.py`。
