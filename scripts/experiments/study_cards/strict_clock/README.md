# 诊断的时间边界实验

[预案](../../../../outputs/pa_opsd/strict_clock_20261216_r1/预案.md) · [复核结果](../../../../outputs/pa_opsd/strict_clock_20261216_r1/结果.md) · [追加时钟检验](../../../../outputs/pa_opsd/strict_clock_20261216_r1/时钟歧义.md)

固定 420 人拟合，二阶段 140、开发 140 离线评测。公开历史通过既有解析器提取 199 条，模型只见题干和更早作答统计。重训从未使用同秒记录的结果。追加检验调用旧权重，训练时原权重见过训练学生同秒结果。部署时允许另读同秒时间和知识点集合。新模型均未接入写作提示。

在根目录运行，需已有的本地分词和 sklearn 依赖，输入位于 gold_evidence_first/inputs_v1、harness_release_20261216_r2 和 harness_paired_20261216_r1。回放沿用现有分割和时间戳解析器。每次新建目录，不能覆盖已有拟合和预测。

```powershell
$env:PYTHONPATH=".;.codex_tmp/diagnosis_probe_deps"
$src="outputs/pa_opsd/strict_clock_20261216_r1"
$out="outputs/pa_opsd/strict_clock_replay_"+(Get-Date -Format yyyyMMdd_HHmmss)
New-Item -ItemType Directory -Path $out
Copy-Item "$src/预案.md","$src/时钟歧义.md" -Destination $out
$m="scripts.experiments.study_cards.strict_clock"
python -X utf8 -m "$m.train" $out/fit01
python -X utf8 -m "$m.evaluate" $out/eval02 $out/fit01
python -X utf8 -m "$m.interval" $out/clock01
python -X utf8 -m "$m.interval_eval" $out/clock_eval01 $out/clock01
python -X utf8 -m pytest -q tests/test_strict_clock.py
```

train 写出训练内组件分组、各折梯度检查、选择、特征、模型和盲预测。evaluate 重载模型，去掉同秒历史和非诊断字段后重建预测，并复现旧模型的严格读出，再合并标签。interval 仅在有同秒同知识点且旧严格读出为回忆时，重算两项间隔为零的诊断，不更改原始学生记录。interval_eval 核查锁定的盲预测后计算分类结果、四类召回和按题聚类的配对差。命令不启动 GPU，也不请求裁判。
