# 真实轨迹对照与教师技能准入

[运行目录](../../../outputs/pa_opsd/tutor_transition_20261217_r1/) · [选样](../../../outputs/pa_opsd/tutor_transition_20261217_r1/快循环.md) · [主对照](../../../outputs/pa_opsd/tutor_transition_20261217_r1/预注册.md) · [额外三组](../../../outputs/pa_opsd/tutor_transition_20261217_r1/片段编号.md)

输入来自 tutor_admit 的 lineage01/examples.jsonl，每位学生三代普通稿。选取三次判定完整且合格状态发生变化的 11 人。固定 420 人中选另外 24 人作为验证。备课使用北邮 DeepSeek V4 Flash。教师 Qwen2.5-7B-Instruct 取 live3 联合 42 后继适配器。11 个条件各 24 份，保持同样的可见记录、顺序、诊断和教学策略，只改系统消息里的备课信息。全程冻结推理，无训练、无语义诊断请求，不启用封存集。所有编号按训练池，不对应开发集序号。

执行须经当次 GPU 和 DK 授权。以下是实际运行顺序，在项目根执行，依赖前置路径、绑定端口和文件哈希。既有目录禁止覆写，重跑需更新实验名、绑定、旧路径验证和新输出目录。ship 复用 tutor_admit 的包和回传方式。只有 fit 路径用于本轮。先核查无窗口接入，然后打包、等待空闲、零更新重放与推理。

```powershell
$m='scripts.experiments.tutor_transition'
$b='outputs/pa_opsd/tutor_transition_20261217_r1'
python -B -X utf8 -m "$m.derive" hidden "$b/derive01"
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.apply" hidden "$b/apply01"
python -B -X utf8 -m "$m.index" hidden "$b/index01"
python -B -X utf8 -m pytest -q tests/test_tutor_transition.py
python -B -X utf8 -m "$m.pack" "$b/fit01_in" apply01
python -B -X utf8 -m "$m.audit" "$b/diag01" diag
python -B -X utf8 -m "$m.ship" hidden "$b/fit01" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit01" fit01
python -B -X utf8 -m scripts.experiments.tutor_admit.assess hidden "$b/dk01" judge audit_fit01
python -B -X utf8 -m "$m.attribution" "$b/exposure01" inspect
python -B -X utf8 -m "$m.evaluate" "$b/report01" audit_fit01 dk01
python -B -X utf8 -m "$m.attribution" "$b/common01" restricted
python -B -X utf8 -m scripts.experiments.tutor_admit.progress "$b/usage01" ledger
python -B -X utf8 -m "$m.handover" hidden "$b" check
```

原稿放在 fit01/result。audit_fit01 中的 blind 与 links 分别是同人同文去重的回复和逐组映射。研究盲核按 tutor_admit 的固定规则。报告的 target 要求整稿无已识别错误、明确有具体联系、且同句出现正确旧题号和作答正误。不是 LongTutor 官方 Content。研究判定有漏检与误判风险，不能用于修改原稿。report01 给全分母主统计，common01 只作备课都可用的补充分析。若一组备课未获有效输出，普通提醒仍保留。仅凭得到高分的个例不能提前打开慢循环。
