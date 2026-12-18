# 用真实辅导中的旧题关系检查技能能否迁移

[结果](../../../outputs/pa_opsd/tutor_relation_20261217_r1/结果.md) · [方案](../../../outputs/pa_opsd/tutor_relation_20261217_r1/预注册.md) · [续写定位](../../../outputs/pa_opsd/tutor_relation_20261217_r1/续写对照.md)

依赖项目 Windows 环境、北邮研究评分接入与已校验的本地 Qwen2.5-7B-Instruct。未改 V3 训练入口。下列为本次归档顺序，复跑先换一个同级空目录。输入依赖 tutor_balance 的 panel01、fit01、report01，tutor_lineage 的固定训练池、既有短句监督与 live3 权重，以及 grounded_opd 的联合 42。复用本次提炼和评分文件时先核对散列与请求。语义请求须有对应授权。

```powershell
$a='scripts.experiments.tutor_relation'
$o='outputs/pa_opsd/tutor_relation_20261217_r1'
$v='.codex_tmp/twins-cu128-1217/Scripts/python.exe'
python -B -X utf8 -m "$a.source" audit "$o/audit01"
python -B -X utf8 -m "$a.source" hidden "$o/derive01"
python -B -X utf8 -m "$a.panel" "$o/panel01"
python -B -X utf8 -m "$a.induce" hidden "$o/derive03"
python -B -X utf8 -m "$a.prepare" hidden "$o/notes02" gate
python -B -X utf8 -m "$a.check" inputs "$o/input01" notes02
python -B -X utf8 -m "$a.audit" "$o/verify01"
& $v -B -X utf8=0 -m "$a.hidden" teacher "$o/gpu01" input01
python -B -X utf8 -m "$a.check" review "$o/blind01" gpu01 input01
python -B -X utf8 -m "$a.check" hidden "$o/judge01" blind01
python -B -X utf8 -m "$a.check" score "$o/report01" blind01 judge01
python -B -X utf8 -m "$a.prefix" prepare "$o/matrix01"
& $v -B -X utf8=0 -m "$a.hidden" prefix "$o/probe01" matrix01
python -B -X utf8 -m "$a.analysis" "$o/stats01" matrix01 probe01
& $v -B -X utf8=0 -m "$a.hidden" replay "$o/replay01"
python -B -X utf8 -m "$a.analysis" ledger "$o/ledger01"
python -B -X utf8 -m "$a.inspect_cases" "$o/view01"
```

归档保留初版与超长失败。derive01 保留六人请求作为下一步输入。derive02 的上限为 1800，derive03 使用 5200。复跑先复制预注册、预算更正、技能检查和续写对照文件。notes01 为未清理卡片前的双组请求，仅复用不含卡的 off，notes02 使用清理后的 on。原始备课入口见运行目录 notes01_entry.py，重做时可将它以模块名 notes01_entry 放在本包下，以与 prepare 相同的 hidden 命令运行到 notes01。对比使用相同用户消息、历史编号及推理参数。额外 DK 盲审在输入中仅含题面、历史和原稿。主指标为附加判定 O+ 并核实指定题号与正误，失败保留分母。另做固定真实前文、无重复惩罚的概率检查与实际生成重放。三者不能互换。本包无权重训练和官方评分。

补充离线复核命令为 `python -B -X utf8 -m "$a.verify" "$o/final01"`。
