# 用独立备课提示检查导师讲解

[预案](../../../../outputs/pa_opsd/plan_check_20261216_r1/预案.md) · [结果](../../../../outputs/pa_opsd/plan_check_20261216_r1/结果.md) · [方法审阅](../../../../outputs/pa_opsd/plan_check_20261216_r1/审阅.md) · [逐人查阅](../../../../outputs/pa_opsd/plan_check_20261216_r1/view01/数学复核.html)

已完成。公开原稿由 lesson_rank 的 pack01 提供，题面提示来自 plan_bridge 的 plan，成对改写及返回的 7B 输出取自 tutor_replay。固定 420/140，43 个训练题拟合文本偏好，开发 38 对人工改写、86 人无图回复和 140 人原序六稿核对。无新 GPU、语义裁判或封存集访问。评分均从同一人的逐字旧稿核验，缺分保留。三份约定与判读存在运行目录。

## 归档命令

从 D:/OPSD 在隐藏进程顺序运行，日志和错误分别落在新目录。以下是本次执行参数。复跑须新建目录，调整 freeze.py 的 BASE 并复制三份约定。按新顺序校验判读，原始文件禁止覆盖。若需重现历史核验，audit 模块还要读取本次保留的 stats01，比对四份未改变的逐人文件。

```powershell
$m='scripts.experiments.study_cards.plan_check'
$v='outputs/pa_opsd/plan_check_20261216_r1'
python -X utf8 -m "$m.freeze" smoke smoke01
python -X utf8 -m "$m.freeze" full freeze01
python -X utf8 -m "$m.edits" edits01
python -X utf8 -m "$m.assess" stats02
python -X utf8 -m "$m.learn" short fitshort01
python -X utf8 -m "$m.learn" full fit01
python -X utf8 -m "$m.transfer" transfer01
python -X utf8 -m "$m.audit" audit01
python -X utf8 -m "$m.blind" list blind02
# 核对 view.jsonl 与判读.txt 一一对应
python -X utf8 -m "$m.blind" score diff01
python -X utf8 -m "$m.view" view01
python -X utf8 "scripts/experiments/study_cards/plan_check/check_view.py" "$v/view01"
python -X utf8 -m unittest discover -s tests -p test_plan_check.py
```

freeze 与 learn 保留原始候选序号、相似度、归一化特征及权重。edits 在独立进程读取已冻结的人工改写，仅用于评估。assess、transfer 输出 results.json 和逐题配对，审计由 audit 在原始回执上复核。blind 仅判定回放原文改变者，同文对差值计零。结果不能推算绝对错误率。
