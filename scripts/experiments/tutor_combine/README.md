# 复查 LongTutor 跨题备课与实际三轮导师的表现

[结果](../../../outputs/pa_opsd/tutor_combine_20261217_r1/结果.md) · [复核记录](../../../outputs/pa_opsd/tutor_combine_20261217_r1/审阅.md) · [30 人研究设定](../../../outputs/pa_opsd/tutor_combine_20261217_r1/预注册.md) · [140 人轨迹设定](../../../outputs/pa_opsd/tutor_combine_20261217_r1/跨代复核.md)

两项独立工作，均为零更新生成。训练实现与终点主比较在 [tutor_admit](../tutor_admit/README.md)。输入为 tutor_lineage 固定训练池、开发集和 live3 父代，tutor_admit 前三轮的 LoRA 和旧评分，tutor_transition 已提取的经验。所有数据采用相对仓库根路径，必须保留原始归档。已有运行禁止覆盖。重新运行需重新绑定新目录、开发集核对、当前实例与已授权阶段，复核不可变输入哈希。代码仅对这次端口、主机和目录生效。下方为这次的历史命令，网络任务由隐藏入口启动。

~~~powershell
$m='scripts.experiments.tutor_combine'
$h='scripts.experiments.tutor_admit'
$b='outputs/pa_opsd/tutor_combine_20261217_r1'
$r='../tutor_admit_20261217_r1'
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.plan" hidden "$b/step01"
python -B -X utf8 -m "$m.pack" "$b/fit01_in" step01
python -B -X utf8 -m "$m.audit" "$b/diag01" diag
python -B -X utf8 -m "$m.ship" hidden "$b/fit01" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit01" audit fit01
python -B -X utf8 -m "$h.assess" hidden "$b/dk01" judge audit_fit01
python -B -X utf8 -m "$m.study" "$b/report01" report audit_fit01 dk01
python -B -X utf8 -m "$m.study" "$b/view01" viewer report01 fit01_in
python -B -X utf8 -m "$m.curve" "$b/fit02_in" prepare
python -B -X utf8 -m "$m.ship" hidden "$b/fit02" start
python -B -X utf8 -m "$m.curve" "$b/audit_fit02" audit fit02
python -B -X utf8 -m "$h.official" hidden "$b/content01" grade audit_fit02 "$r/content_parent01" "$r/content_final01" "$r/content_curve01"
python -B -X utf8 -m "$m.trend" "$b/trend01" fit02 content01
python -B -X utf8 -m "$h.progress" "$b/usage01" ledger
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_combine.py
~~~

第一项依据 108 号单题形成的假设，step01 由同一个外部模型按普通或经验备课要求各作一条第一步。pack 只改系统消息，每名学生六个条件使用同一用户消息。worker 先复现旧回复，后由两份权重各自完整生成。audit 将同人完全相同的原文去重后交给原有 assess 盲核。study 按人配对、按题聚类，原文、判定理由与同句检查见 report01/detail.jsonl。这里的额外评分不能代表 Content。

第二项由 trajectory 逐个加载旧权重，前 16 人必须逐词元复现才继续，失败中止。普通输入使用原 dev.jsonl，零技能检索。curve 复核原始推理批次、提示、ID 和版本并制作同人同文的评分清单。official 使用固定 LongTutor 上游 Content 函数，trend 与旧结果核对后输出每人六份原稿和分数。旧末代主检验保持不变，中间点仅供探索。调用量在 usage01/report.json，恢复和从未运行的情况须分开记账。结束由 handover 核查回传及空闲，按项目要求发送提醒，不在代码中关机或释放。
