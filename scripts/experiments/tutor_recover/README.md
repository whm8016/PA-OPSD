# 三代 LongTutor 导师的教学动作恢复核查

[实验与逐稿入口](../../../outputs/pa_opsd/tutor_recover_20261217_r1/结果.md) · [审阅](../../../outputs/pa_opsd/tutor_recover_20261217_r1/审阅.md) · [研究问题](../../../outputs/pa_opsd/tutor_recover_20261217_r1/方案.md)

输入是 tutor_order 的 fit05、三代权重与 19 人判定，tutor_lineage 训练池及上游固定诊断。输出为三种外部提炼卡、24 人七条件盲核、逐人转移、题面分层、HTML 和调用账本。已完成单种子冻结权重对照。未训练新模型。未实现 SEED 的自分析训练或 Skill-SD 的蒸馏。原有三份权重均属历史 SFT 研究分支。

以下记录实际操作顺序，归档路径禁止覆盖。原运行绑定实例、权重、计划、历史失败状态与目录。新实验要另建目录并更新绑定与路径检查。先核对实例，DK 运行需相应授权。接入、远程、DK 和通知均用隐藏子进程。第一版九次均失败，pending 只补首项失败后未派发的两组。compile 是另定方案后的第二版。

```powershell
$b='outputs/pa_opsd/tutor_recover_20261217_r1'
$m='scripts.experiments.tutor_recover'
$h='scripts.experiments.tutor_admit'
python -B -X utf8 -m "$m.mine" hidden "$b/mine01"
python -B -X utf8 -m "$m.pending" hidden "$b/shuffle01" shuffle
python -B -X utf8 -m "$m.pending" hidden "$b/chrono01" chrono
python -B -X utf8 -m "$m.compile" "$b/fit01_in"
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.ship" hidden "$b/fit01" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit01" fit01
python -B -X utf8 -m "$h.assess" hidden "$b/dk01" judge audit_fit01
python -B -X utf8 -m "$m.handover" hidden "$b" check
python -B -X utf8 -m "$m.handover" hidden "$b" notify
python -B -X utf8 -m "$m.study" "$b/report01" report audit_fit01 dk01
python -B -X utf8 -m "$m.study" "$b/view01" viewer report01
python -B -X utf8 -m "$h.progress" "$b/usage01" ledger
python -B -X utf8 -m "$m.recovery" "$b/pair01" report01
python -B -X utf8 -m "$m.strata" "$b/scope01" report01
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_recover.py
```

本地重算仅需从 study 的 report 开始，以新目录名替换新输出及后续引用。整稿由隐藏组别的 DeepSeek 进行附加核查。具体联系要求通过整稿、明确旧题关系用于本题下一步并有同句题号与正误。每组 24 人，缺判一律不通过。指标与门槛见[准入](../../../outputs/pa_opsd/tutor_recover_20261217_r1/准入.md)。recovery 在同一学生上区分曾经通过、失去、找回和新增。strata 读取结果汇总前按题面编写的适用范围。两者为解释性统计。
