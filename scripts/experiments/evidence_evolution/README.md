# 自适应历史取证的自评验证

2026-12-14。独立 CPU 研究，Python 3.11+、NumPy、SciPy、pytest。使用本地 XES3G5M 与 EdNet KT1 原档、Gold 划分排除清单和公开训练开发题。历史题库共享。当前目标、学生和评分分开。[论文式报告](../../../docs/自进化_自适应取证的反馈偏差与分叉回放_20261214.md) · [审阅](../../../outputs/evidence_evolution/交付审阅_20261214.md)

## 复现

在 D:/OPSD 的 PowerShell 运行。示例创建一个未占用的实验目录。每个脚本只写新目录。个人日志和逐条记录留在本地。运行需已有原始数据与项目环境，不需要网络、GPU、语言模型或裁判。

~~~powershell
$env:PYTHONPATH=(Get-Location).Path
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="2"
$d="scripts/experiments/evidence_evolution"
$o="outputs/evidence_evolution/repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m pytest -q tests/test_evidence_evolution.py
python "$d/prepare.py" "$o/xes01" xes 0
python "$d/prepare.py" "$o/ed01" ednet 120000
foreach($key in "x","e"){
    $data=if($key -eq "x"){"$o/xes01"}else{"$o/ed01"}
    $fit="$o/confirm_${key}01"
    $score="$o/score_${key}01"
    python "$d/confirm.py" $data "$o/smoke_${key}01" smoke
    python "$d/score.py" "$o/smoke_${key}01" "$o/scoresmoke_${key}01"
    python "$d/confirm.py" $data $fit
    python "$d/score.py" $fit $score
    python "$d/audit.py" $fit $score "$o/audit_${key}01"
    python "$d/intervene.py" $fit "$o/null_${key}01"
    python "$d/one_path.py" $fit "$o/pathsmoke_${key}01" smoke
    python "$d/one_path.py" $fit "$o/path_${key}01"
    python "$d/benchmark.py" $fit $data "$o/bench_${key}01"
}
python "$d/calendar_check.py" "$o/xes01" "$o/x_time01" "$o/time_fit01"
python "$d/score.py" "$o/time_fit01" "$o/time_score01"
python "$d/verify_update.py" "$o" "$o/update02"
python "$d/extension.py" "$o/ed01" "$o/ed02"
python "$d/fixed.py" "$o/confirm_e01" "$o/ed02" "$o/fixed_e01"
python "$d/demo.py" "$o" "$o/demo01"
~~~

## 输入、实现和输出

- prepare.py 使用 data/xes3g5m/official/XES3G5M 与 data/ednet/EdNet-KT1.zip、contents/contents/questions.csv。复用 skill_evolution.prepare 的题干规范化及文件摘要。Gold 只读 split_manifest.json 的排除标识和 development 的 train、prompts，不读 sealed。分库按哈希确定。manifest.json 给出哈希，items.json 为题库角色、题干哈希或材料号、知识点，reference.json 是参考学生与题目统计。
- fit、dev、test.npz 是本专项内部三组。idx 列为学生、时间秒、当前题、实际正误。history 最后一维为历史给题时间、题号、正误、保守结束时间秒。related 为知识点交集指示。确认代码把目标列覆盖成 −1，再执行更新与推理。
- branch.py 是分叉回放和三轮累积估计。confirm.py 输出按种子分开的训练清单、信用表、完整选择动作及旋转干预差值。actions 的列为 32 个历史位置中的零起始索引，shuffled_y 为打乱对照的历史标签。线上等价入口是 Policy.walk 的四步调用。离线训练时才允许查看全部候选正误。训练使用同一策略父代的旧题残差，未将新题正误用于更新。
- score.py 从保存的选择恢复逐题读出，产出 scores.npz、summary.json 及分母。分数高表示倾向答对。summary 的 delta 为 branch3 减本组的百分点，mean 顺序为配对加权及题等权。audit.py 显式枚举配对并按单例重建分支。verify_update.py 按学生重建训练更新。intervene.py 保持其余真实历史，对首条随机正误的期望作精确计算。summary 每行依次为均值、区间两端、平均绝对值和非零比例。
- one_path.py 的 zero、delete、allocate 依次为零控制变量、删除控制变量、按上一轮误差设计下一轮的抽样概率。此处 delete 是校正过的估计，和 confirm 的未校正 delete 须区分。benchmark.py 单独比较高效精确和抽样目标生成器。正式 confirm 的通用实现为兼容第五条补齐会额外选第五条。
- extension.py、fixed.py 是 EdNet 新用户复验。calendar_check.py 把 XES 的参考和训练截止时间移到 2021-01-01 UTC。demo.py 从已存的首条干预路径构造离线查看器。无需外部服务。
- 先导 learn.py、credit.py、replay.py、branch.py 依次尝试逐位置反事实回归、逐题相关、固定排序互评和自适应回放。均以数据目录和新的输出目录为位置参数，learn.py 先导另加 --seeds 42。复跑与主结果无依赖关系。代码清理前快照在 [source_pilot01](../../../outputs/evidence_evolution/source_pilot01/)。

全部指标限于本地风险排序和自评，不属于 LongTutor 官方成绩。未更改 action_distillation、OPSD 或上游库。
