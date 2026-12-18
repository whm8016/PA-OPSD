# LongTutor 三轮反馈训练

[预注册](../../../outputs/pa_opsd/tutor_sentence_20261217_r1/预注册.md) · [训练对照](../../../outputs/pa_opsd/tutor_sentence_20261217_r1/训练对照.md) · [追加实验依据](../../../outputs/pa_opsd/tutor_sentence_20261217_r1/再犯验证.md) · [结果](../../../outputs/pa_opsd/tutor_sentence_20261217_r1/结果.md)

采用 tutor_relation 已划分的两个子集。父代为 tutor_lineage 的 live3 LoRA，本地离线基座和 NF4 校验由 tutor_balance.Engine 提供。全部输出在 outputs/pa_opsd 的独立运行目录下。主线不覆盖 V3、原始模型或封存集。

## 调用关系

1. panel.py 对接经过哈希核验的旧样本清单。start.py 做普通输入的父代生成，原学情、预测诊断、策略不变。tutor_repair.task.status 做不依赖 DK 的格式核对。
2. repair.py 让 DK 查看 12 份父代原稿和对应历史，给三个完整教学句。build.py 固定保留开头，记录对候选的逐条修改，建立直接标签。即使复用题号，新请求返回的文稿也可能不同。代码中的人工订正只适用于本批题目和旧稿，重新生成须重新复核，禁止原样用于其他学生。
3. review.py 随机打乱后按同一评审提示盲核。objective.py 把当前错误映射到句子权重。fit.py 调用 7B 做一个短批，恢复起点后独立重做一次并检查哈希。cycles.py 仅在通过短批后运行。共享的第一轮检查点含权重、AdamW 状态及步数。轮间复用一份基座，独立恢复上一轮状态。不把当前稿、订正、评分或技能附加到普通输入。
4. retain.py 为看到训练例退步后增加的探索对照，复用相同第一轮，witness.py 让 DK 判断先前的数学错误是否得到可核实的纠正，证据见 proof04、proof_next。proof_live02 为对原动态轨迹做的事后复核，不参与原主实验训练。
5. second.py 汇合最终生成的 5 组原文，按学生和全文去重后匿名展示，额外核对见 read01。inspect_run.py 与 extra_audit.py 读取训练、生成、梯度和逐题分数核验。view.py 用静态 HTML 显示原文。反馈权重可变，验证按完整原稿评审。研究盲审与 LongTutor 官方评测分开。

## Windows 运行方法

下列命令给出原始归档编号。新跑须新建空目录并复制本轮方案、训练对照、追加方案、盲核约定四个文档，保留旧运行。平台 GPU 和 DK 受项目接入规范及对应授权约束。GPU 走无窗口启动器，后台评分也用无窗口子进程。默认 Python 负责预处理和联网复核，虚拟环境只跑模型。若只要复查已归档结果，直接使用末尾的离线命令并换空的结果子目录。

```powershell
$d='outputs/pa_opsd/tutor_sentence_20261217_r1'
$m='scripts.experiments.tutor_sentence'
$v='.codex_tmp/twins-cu128-1217/Scripts/python.exe'
$py=(Get-Command python).Source
python -B -X utf8 -m "$m.panel" "$d/panel01"
& $v -B -X utf8=0 -m "$m.hidden" start "$d/start01"
python -B -X utf8 -m "$m.repair" hidden "$d/repair01"
python -B -X utf8 -m "$m.review" hidden "$d/init01" start01 fit parent
python -B -X utf8 -m "$m.build" "$d/build01"
& $v -B -X utf8=0 -m "$m.hidden" fit "$d/smoke02"
& $v -B -X utf8=0 -m "$m.hidden" cycles "$d/train02" $py
python -B -X utf8 -m "$m.review" hidden "$d/test01" train02 reserve parent_replay plain fixed live
python -B -X utf8 -m "$m.witness" hidden "$d/proof04" init01 train02_grade_common1
python -B -X utf8 -m "$m.witness" hidden "$d/proof_live02" init01 train02_grade_common1 train02_grade_live2
& $v -B -X utf8=0 -m "$m.hidden" retain "$d/retain01" $py
python -B -X utf8 -m "$m.second" combine "$d/all01_blind" train02/parent_replay train02/plain train02/fixed train02/live retain01/retain
python -B -X utf8 -m "$m.second" sheet "$d/read01" all01
python -B -X utf8 -m "$m.review" hidden "$d/extra01" retain01 reserve retain
```

保留初始失败。smoke01 和 train01 为未启用确定性计算的版本，原始入口见 train01/entry_before。proof01 超限，proof02 引文未通过连续原文检查。proof03 改为可追溯的句子序号，但 202 号选到了等价变形，proof_live 还因路径错误中止。proof04 指明研究者复核过的那处等式，输出缺失时不解除旧错误。不依据匿名核对结果重训。

## 离线核验

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_tutor_sentence.py
python -B -X utf8 -m "$m.inspect_run" "$d/audit01" train02 test01
python -B -X utf8 -m "$m.extra_audit" "$d/audit_extra01" train02 retain01 test01
python -B -X utf8 -m "$m.extra_audit" ledger "$d/ledger01"
python -B -X utf8 -m "$m.second" compare "$d/second01" read01 test01 extra01
python -B -X utf8 -m "$m.exposure" "$d/exposure01"
python -B -X utf8 -m "$m.view" "$d/view02"
```

compare 读取事先另存的匿名逐稿复核 marks.jsonl，每个对象有 j、code 和 why 字段。不得先读取对应组别再补做匿名评分。
