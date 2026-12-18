# 旧题引用监督、选稿和生成前分流

[本轮结果](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/结果.md) · [逐人查看](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/逐人对读.html) · [审阅](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/审阅.md)

项目根 D:/OPSD。Python UTF-8，PYTHONPATH 包含仓库根和 .codex_tmp/diagnosis_probe_deps，OpenBLAS 和 OMP 各 1 线程。运行目录下保存[预案](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/预案.md)、[时间及轨迹复核](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/补充核验.md)和[追加实验约定](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/分流预案.md)。同一环境另建新目录，三份约定按原文件名复制。以下为 Windows 隐藏 Python 子进程参数。必须保留输出及标准流，不覆盖已有实验。

```powershell
$pkg='scripts.experiments.study_cards.evidence_choice'
$q='outputs/pa_opsd/evidence_choice_NEW'
python -X utf8 -m "$pkg.choose" "$q/freeze01"
python -X utf8 -m "$pkg.compare" "$q/freeze01" "$q/compare01"
python -X utf8 -m "$pkg.exposure" "$q/exposure01"
python -X utf8 -m "$pkg.timeline" $q "$q/timeline02"
python -X utf8 -m "$pkg.controls" $q "$q/controls01"
python -X utf8 -m "$pkg.dispatch" $q "$q/dispatch01"
python -X utf8 -m "$pkg.replay" $q "$q/dispatch01" "$q/replay01"
python -X utf8 -m "$pkg.view" $q "$q/逐人对读.html"
python -X utf8 -m pytest -q tests/test_evidence_choice.py tests/test_next_step.py tests/test_next_directions.py tests/test_next_step_repair.py
```

- choose 复核 harness_public 公开池、harness_choice 权重和 lesson_rank 六组同提示原稿。按训练集 420 重新拟合旧题引用概率。仅取训练与开发，跳过中间分组。输出 selection.jsonl 和 lock.json。未直接接到在线服务。
- compare 重用 lesson_rank.evaluate.bind 核验六组北邮评分，另核对 tutor_claims/archive01 中 20 组原文、提示词元、参数和评分散列。每人每份全文优先用归档第一份有效评分。输出逐人原分、策略、命中和可比回复。全分母四项均值，缺分给界，同一来源抵消。controls 在可比学生内另控制模型来源，列出逐题删除结果。
- exposure 逐条核对 grounded_opd 的 uniform、route 和 next_step 的 math 的 420 个训练目标及梯度。timeline 用不同前缀比较实现复核三种子，与真实 199 条历史对齐。输出单次提及、去重题号和同刻错例。按卡上答对支持还是完整历史唯一性判定，见结果说明。
- dispatch 训练额外随机树，输出 main.joblib、折外预测、特征、决策和散列。只用可信的本地归档。新输入调用 dispatch.inputs 传入原公开行以及原写作卡 public，按模型 predict_proba 的第二列至少 0.5 选择修订示范权重，否则用原联合 42。只需一次生成。replay 先重载再删除所有同秒记录核实预测，最后取回原叙述的分数。view 只展示发生改变者。未替换项目默认配置。

本轮不改 7B、不重采样、无语义 API，原参照与分流实验均为探索。独立译码与计数脚本 [verify.py](../../../../outputs/pa_opsd/evidence_choice_20261216_r1/verify.py) 可复制到复现目录执行。它绑定本轮样本数、固定实验结果与相对路径，不是外部数据校验器。
