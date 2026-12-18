# 同一道旧题在不同新题上的技能准入

[计划](../../../outputs/pa_opsd/tutor_twins_20261217_r1/准入.md) · [本机约定](../../../outputs/pa_opsd/tutor_twins_20261217_r1/本地复核.md) · [评价与验算](../../../outputs/pa_opsd/tutor_twins_20261217_r1/评审约定.md) · [论文](../../../outputs/pa_opsd/tutor_twins_20261217_r1/研究依据.md)

本目录只实现开题 v3 第 175 段的候选技能提炼和配对验证。固定训练池。旧的 7B 导师原稿提供经验来源。DK 提炼并在同一规则下为不同新题备课。指定、单题、错配和配对四组的学生学情、目标旧题和生成预算相同。普通组不指定旧题，单独作为参照。没有改变诊断或训练 7B 参数，没有向学生展示另一人的学习记录。生成后无剪裁或替换。

- source.py 检查 tutor_lineage 的 420 人、旧三轮样本、tutor_forkkl 的原始回答、旧题状态、时间、规范题面及来源互斥。PAIRS 是手工选择的验证题对。每个元组为旧题编号及两名学生在训练池中的序号。
- prepare.py 提供匿名题面，额外对照题来自配对学生或种子 121718 的置换。note 只供 7B 备课，DK 的 audit 不进提示。单题组与配对组都用了同一条提炼经验。以两者的差来估计配对增量，没有隔离技能卡自身和备课模型的作用。
- panel.py 构造 5 × 24 份实际消息和重放批次。audit.py 独立复算输入，核对 LoRA、模型版本、批量与生成词元，再做同人同文去重与匿名乱序。评分通过 tutor_admit.assess，score.py 对指定题增补核查，恢复 120 个位置。view.py 按对展示两份记录和所有原稿。诊断单项离线复核沿用 tutor_order.audit.diagnose。
- 本次北邮不可达，本地独立环境运行。materialize.py 只取公开基座，按已登记的九份 SHA-256 校验。local.py 是最终只读生成入口。按 128 个输入词元分块预填充，前馈层每块最多 80 个位置，左填充按实际长度给位置编号，末个输入词元交给 generate。重复惩罚使用完整原输入。正式生成必须先通过同机短批重复性及独立进程重放。历史低内存试跑的 mapped.py 与 stream.py 不参与最后的标准加载。
- ship.py、worker.py、run.sh 是北邮接入的备选入口，本轮未在远端执行。不可把本机输出当成北邮复现。供应商、实例、端口、哈希和目录绑定均需按运行核实。

## 本轮调用记录

在仓库根目录运行。路径为本次留痕，不直接覆盖。复跑先另建输出目录并按使用版本放入绑定记录。提炼、备课和额外盲审均访问北邮，必须使用当轮授权。受限样本、个体记录及模型均留在本地。参考运行环境见 versions.txt。

```powershell
$g='outputs/pa_opsd/tutor_twins_20261217_r1'
$j='scripts.experiments.tutor_twins'
$v='.codex_tmp/twins-cu128-1217/Scripts/python.exe'
python -B -X utf8 -m "$j.source" hidden "$g/derive02"
python -B -X utf8 -m "$j.prepare" hidden "$g/prep01"
python -B -X utf8 -m "$j.panel" "$g/fit01_in" make
python -B -X utf8 -m "$j.audit" "$g/inputs01" inputs
python -B -X utf8 -m "$j.materialize" hidden "$g/base01"
& $v -B -X utf8 -u -m "$j.local" hidden "$g/pilot07" 8 pilot
python -B -X utf8 -m "$j.audit" "$g/pilot_check07" local pilot07
& $v -B -X utf8 -u -m "$j.local" hidden "$g/read01" 8 read
python -B -X utf8 -m "$j.audit" "$g/blind01" local read01
python -B -X utf8 -m scripts.experiments.tutor_admit.assess hidden "$g/dk01" judge blind01
python -B -X utf8 -m "$j.score" "$g/report01" blind01 dk01
python -B -X utf8 -m "$j.view" "$g/view01" report01
python -B -X utf8 -m scripts.experiments.tutor_admit.progress "$g/usage01" ledger
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_twins.py
```

外层 PowerShell 可能在输出日志后返回成功。运行成功须看对应 done.json、passed.json、原始文件哈希及实际条数，禁止只检查外层退出码。

## 完成状态和离线复核

[研究结果](../../../outputs/pa_opsd/tutor_twins_20261217_r1/结果.md) · [同题原稿浏览](../../../outputs/pa_opsd/tutor_twins_20261217_r1/view01/同一道旧题.html) · [审阅与账本](../../../outputs/pa_opsd/tutor_twins_20261217_r1/审阅.md)。本地 120 份原稿已完成，配对组未通过事前要求，未启动后续训练。实际使用 [after_read.py](../../../outputs/pa_opsd/tutor_twins_20261217_r1/receipt01/after_read.py) 在生成后完成清单、盲审、分数、浏览页、敏感性分析和用量记录。此快照绑定旧进程号。campus.py 是独立网络诊断和评审备选，未参与本轮调用。复核已有输出不需要 DK。

```powershell
python -B -X utf8 -m "$j.robust" "$g/robust01" report01
python -B -X utf8 -m "$j.inspect_math" "$g/manual01" report01
```

上列为归档参数，再次核验要换新输出目录。inspect_math 使用本次 120 份匿名记录的锁定标注，不能用于另一批原稿。report01 保留 DK 原判，manual01 只追加明确错误的否决结果。
