# LongTutor 真实草稿的跨学生审查与受控蒸馏

本次记录 [tutor_reflect_20261217_r1](../../../outputs/pa_opsd/tutor_reflect_20261217_r1/结果.md)。单轮研究实验。只从原 LongTutor 训练池取材。固定诊断，生成教学正文。无分类器、无学生端改写、未训练技能提炼器。

## 入口与存档

在 D:/OPSD 用 Python 模块启动。以下为归档命令，目录创建具有排他性。回放需另建目录，重新核对用户授权、GPU 和各路径锁，不在旧目录上重跑。审核原数据可直接运行最后的测试。隐式依赖包括 tutor_lineage 的 live3、tutor_pivot 的分歧记录、tutor_admit 的辅助盲评、tutor_transfer 的 engine、study_cards 的因果打分和北邮环境。远端调用固定权重与代码散列，禁止覆盖旧输出。

```powershell
$m='scripts.experiments.tutor_reflect'
$b='outputs/pa_opsd/tutor_reflect_20261217_r1'
python -B -m "$m.induce" hidden "$b/derive02"
python -B -m "$m.revise" hidden "$b/derive03"
python -B -m "$m.panel" "$b/panel03"
python -B -m "$m.access" hidden "$b/access01"
python -B -m "$m.ship" hidden "$b/check01" check
python -B -m "$m.prepare" "$b/fit01_in"
python -B -m "$m.ship" hidden "$b/fit01" start
python -B -m "$m.audit" "$b/audit_fit01" fit01
python -B -m "$m.propose" hidden "$b/advice01" gate
python -B -m "$m.prepare" "$b/fit03_in"
python -B -m "$m.ship" hidden "$b/fit03" start
python -B -m "$m.audit" "$b/audit_fit03" fit03
python -B -m "$m.locked" hidden "$b/advice02" gate
python -B -m "$m.second" "$b/fit06_in" make
python -B -m "$m.ship" hidden "$b/fit06" start
python -B -m "$m.second" "$b/audit_fit06" audit fit06
```

对 03、06 分别执行下方盲审和汇总。06 复用 03 的同人同稿普通组。正式学生检查才用 05。所有语义请求均需对应授权。此处是附加研究性判别，不能当作 LongTutor 官方 Content 或 Diagnosis。

```powershell
$k='06'
python -B -m scripts.experiments.tutor_admit.assess hidden "$b/dk$k" judge "audit_fit$k"
python -B -m "$m.report" "$b/report$k" report "audit_fit$k" "dk$k"
python -B -m "$m.report" "$b/view$k" view "audit_fit$k" "report$k"
```

经原文复核后以 admission.json 绑定准入组别、核对文件和评分。短批 04 检验同一前缀、更新与生成解析。正式 05 从父代重开。训练时教师独见父代草稿与建议，学生在自己的输出上学习。损失详见 objective.py，训练计划和回滚条件见运行目录。各阶段保留候选、建议、原文、盲评映射、错误与失败请求。

```powershell
python -B -m "$m.train_panel" hidden "$b/train_advice01"
python -B -m "$m.ship_train" hidden "$b/check02" check
python -B -m "$m.train_panel" "$b/fit04_in" short
python -B -m "$m.ship_train" hidden "$b/fit04" start
python -B -m "$m.train_audit" "$b/audit_fit04" fit04
python -B -m "$m.train_panel" "$b/fit05_in" full
python -B -m "$m.ship_train" hidden "$b/fit05" start
python -B -m "$m.train_audit" "$b/audit_fit05" fit05
# 执行上面的 05 盲审汇总之后再检查逐人配对
python -B -m "$m.review" "$b/review02" 03 06 05
python -B -m pytest -q -p no:cacheprovider tests/test_tutor_reflect.py
```

主指标为整稿无附加盲审错误且同句题号及作答正误可核。明确联系还须提取了旧题数学关系并用于当下。每人一题，保留失败分母。比较依靠同人配对，双侧精确检验与 Holm 校正，未用开发集或封存集。

事后核查从锁定的正式面板抽出原始审稿材料。材料不等于教师自由生成，输出只用于描述。详细回执对比首批，核实优化及 token 数。实验目录的 binding.json、准入和训练计划均作为输入留存。运行涉及费用的入口须按项目实验授权执行。

```powershell
python -B -m "$m.feedback" "$b/materials01" inputs
python -B -m scripts.experiments.tutor_admit.assess hidden "$b/dk_inputs01" judge materials01
python -B -m "$m.feedback" "$b/feedback01" summary
python -B -m "$m.receipt" "$b/receipt01"
python -B -m scripts.experiments.tutor_admit.progress "$b/usage01" ledger
python -B -m "$m.handover" hidden "$b" check
```

已完成一轮实训和预留读出。原文复核有分项漏判及同一判断标准前后不一，跨代继承条件未通过，未启动第二代。
