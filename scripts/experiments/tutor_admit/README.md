# 同一位学生，给定旧题事实后能自己讲对吗

[实验目录](../../../outputs/pa_opsd/tutor_admit_20261217_r1/) · [2026 论文对照](../../../outputs/pa_opsd/tutor_admit_20261217_r1/2026论文与创新边界.md) · [人工提示消融](../../../outputs/pa_opsd/tutor_admit_20261217_r1/提示消融.md) · [自动提炼](../../../outputs/pa_opsd/tutor_admit_20261217_r1/自动经验验证.md) · [跨代训练设计](../../../outputs/pa_opsd/tutor_admit_20261217_r1/循环方案.md)

以固定训练池的真实学生记录和 live3 的 7B 生成作为经验。部署输入沿用 tutor_lineage 的公开中文学情卡，包含固定预测诊断和策略。训练用 DK 复核的两段示范，考察同一条示范的梯度应该怎么分。标签、候选材料和在线反馈分开归档。此处不更新诊断，不产生诊断教师 KL，不调用封存集。

## 已有记录怎么查

- fit02 为 30 人六组零更新提示消融。fit01_in 是未提交的输入准备。audit_fit02 校验重放、逐条分词和输出，blind 隐去来源组别。score01 以 marks.json 对应的本机判定为准。dkscore01 为另一份 DK 判定。diag01 只核对固定诊断。
- induce01 由固定 DK 从 30 份普通原稿提炼一条指令。probe01_in 在另外 24 道题上固定六个条件。与后续训练用的 24 人不同。
- demo01 是格式试验。demo02 和 demo03 合并为统一协议的 79 个候选。review01 逐条检查生成成功者。bank01 和 bank02 的差异见[训练前二次核对](../../../outputs/pa_opsd/tutor_admit_20261217_r1/训练前复查.md)。bank02 是训练唯一入口。训练序号和开发序号各自独立。原始样本 ID 用于核验。
- 每次运行独立目录，已有目录不可覆盖。GPU 运行查同名 _in/manifest.json、packet.tgz、launch.json、run.log、returned.json、result/ 和 audit_阶段名。脚本内工程路径与历史日期固定，重跑需先另建实验根目录并更新相应校验。每个目录的包是该次实际上传版本。远端路径为个人 opsd-bupt/runs 下同名实验。weights 通过目录联接指向当前 Windows 用户的本地 OPSD 缓存。
- DK 检查与演示生成使用 dk.py。每轮保存 jobs、记录、尝试、答案、用量。官方单项使用 official.py 的原版评分函数，固定官方提交与 gold，单独存原文、调用、有效分和失败。不将教学错误核查替代官方分数。所有需要 DK 的命令都受用户当次授权限制。

## 主要命令

以下是实验顺序说明，不能对已有阶段直接重启。运行前设置 PowerShell 变量并完成 access 与无窗口传输检查。所有远程工作均由隐藏进程发起。脚本不操作实例生命周期。

```powershell
$m='scripts.experiments.tutor_admit'
$b='outputs/pa_opsd/tutor_admit_20261217_r1'
python -B -X utf8 -m "$m.plan" "$b/fit02_in"
python -B -X utf8 -m "$m.ship" hidden "$b/fit02" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit02" fit02
python -B -X utf8 -m "$m.score" "$b/score01"
python -B -X utf8 -m "$m.judge" hidden "$b/dkblind01" blind
python -B -X utf8 -m "$m.assess" "$b/dkscore01" report audit_fit02 dkblind01
python -B -X utf8 -m "$m.induce" hidden "$b/induce01" first
python -B -X utf8 -m "$m.probe" "$b/probe01_in" induce01
python -B -X utf8 -m "$m.ship" hidden "$b/probe01" start
python -B -X utf8 -m "$m.assess" "$b/audit_probe01" audit probe01
python -B -X utf8 -m "$m.assess" hidden "$b/dkprobe01" judge audit_probe01
python -B -X utf8 -m "$m.assess" "$b/probe_score01" report audit_probe01 dkprobe01
python -B -X utf8 -m "$m.bank" hidden "$b/demo02" pilot
python -B -X utf8 -m "$m.bank" hidden "$b/demo03" rest demo02
python -B -X utf8 -m "$m.bank" hidden "$b/review01" review demo02 demo03
python -B -X utf8 -m "$m.prepare" "$b/bank01" lock review01
python -B -X utf8 -m "$m.prepare" "$b/bank02" lock review01
python -B -X utf8 -m "$m.prepare" "$b/read01_in" build read
python -B -X utf8 -m "$m.ship" hidden "$b/read01" start
python -B -X utf8 -m "$m.verify" "$b/audit_read01" verify read01
python -B -X utf8 -m "$m.assess" hidden "$b/dkread01" judge audit_read01
python -B -X utf8 -m "$m.verify" "$b/feedback01" feedback audit_read01 dkread01
python -B -X utf8 -m "$m.prepare" "$b/route01" decisions feedback01 parent
python -B -X utf8 -m "$m.prepare" "$b/short02_in" build short 1 - route01 route01
python -B -X utf8 -m "$m.ship" hidden "$b/short02" start
python -B -X utf8 -m "$m.verify" "$b/recheck_short02" verify short02
python -B -X utf8 -m "$m.retrieve" hidden "$b/pullshort02" short02
python -B -X utf8 -m "$m.prepare" "$b/cycle01_in" build train 1 - route01 route01 short02
python -B -X utf8 -m "$m.series" hidden "$b/series01" 1
foreach ($n in '01','02','03') {
  python -B -X utf8 -m "$m.retrieve" hidden "$b/pull$n" "cycle$n"
}
python -B -X utf8 -m "$m.progress" "$b/lineage01" lineage
python -B -X utf8 -m "$m.allocation" "$b/allocation02"
python -B -X utf8 -m "$m.official" "$b/parent_match01" cases parent
python -B -X utf8 -m "$m.official" hidden "$b/content_parent01" grade parent_match01
python -B -X utf8 -m "$m.official" "$b/curve_match01" cases trajectory
python -B -X utf8 -m "$m.official" hidden "$b/content_curve01" grade curve_match01 content_parent01
python -B -X utf8 -m "$m.official" "$b/final_match01" cases cycle03
python -B -X utf8 -m "$m.official" hidden "$b/content_final01" grade final_match01 content_parent01 content_curve01
python -B -X utf8 -m "$m.analysis" "$b/content_report01" content content_parent01 content_final01
python -B -X utf8 -m "$m.progress" "$b/curve01" trajectory content_parent01 content_curve01 content_final01
python -B -X utf8 -m "$m.checkpoints" "$b/check_dev01" audit
python -B -X utf8 -m "$m.checkpoints" "$b/tie01" sensitivity content_report01
python -B -X utf8 -m "$m.analysis" "$b/subset01" subset cycle03
python -B -X utf8 -m "$m.assess" hidden "$b/dksubset01" judge subset01
python -B -X utf8 -m "$m.analysis" "$b/evidence_dev01" evidence subset01 dksubset01
python -B -X utf8 -m "$m.explicit" "$b/evidence03" evidence_dev01 subset01/people.jsonl
python -B -X utf8 -m "$m.supplement" "$b/supplement01"
python -B -X utf8 -m "$m.lesson" "$b/reader01" examples
python -B -X utf8 -m "$m.lesson" "$b/reader02" develop content_report01 evidence_dev01
python -B -X utf8 -m "$m.progress" "$b/usage01" ledger
python -B -X utf8 -m pytest -q tests/test_tutor_admit.py
```

短批 short01 在梯度检查时中止，没有更新。上方为修复后的路径。首次短批审阅字段冲突另见 recheck2_short02。series 完成第二轮与第三轮的读出、反馈及更新。每轮只有 live 的三份读出交给 assess judge，verify feedback 后再由 prepare decisions 决定本轮权重。冻结对照三轮使用 route01，第一轮共享参数。第 3 轮结束后不再收训练反馈。Content 只评教学回复，未跑完整官方端到端。额外研究指标单独列示。部署输入均不含训练提示或示范。

[完整结果](../../../outputs/pa_opsd/tutor_admit_20261217_r1/结果.md) · [实现核查](../../../outputs/pa_opsd/tutor_admit_20261217_r1/审阅.md) · [错误及测试](../../../tests/test_tutor_admit.py)
