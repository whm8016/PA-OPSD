# 同前缀的特权技能教师核查

[假设](../../../outputs/pa_opsd/tutor_forkread_20261217_r1/预注册.md) · [108 号拆分](../../../outputs/pa_opsd/tutor_forkread_20261217_r1/单题拆分.md) · [结果与原文](../../../outputs/pa_opsd/tutor_forkread_20261217_r1/结果.md)

依赖 tutor_transition 的 24 人和对应提示、父代 live3 及 tutor_admit 的 fixed/live 末代。旧权重只用于推理。fit02 在每条父代普通回复首次提及历史正误后固定一段前文，三模型八条件前向，其中四条件做完整续写。fit03 复测同一批 600 个首词位置，校验重复惩罚与原始分数。fit04 追加单题五部分开关，含一个独立通用提示对照。运行目录已存精确包、日志、哈希和原文，不得重写。历史脚本固定实验名、输入位置、主机与端口。用于复跑时另建目录，修改绑定后再做 SSH 和 SCP 隐藏验证，按本次用户授权使用 GPU 和 DK。

```powershell
$m='scripts.experiments.tutor_forkread'
$b='outputs/pa_opsd/tutor_forkread_20261217_r1'
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.pack" "$b/fit02_in"
python -B -X utf8 -m "$m.ship" hidden "$b/fit02" start
python -B -X utf8 -m "$m.audit" "$b/audit_fit02" audit fit02
python -B -X utf8 -m "$m.study" "$b/prob01" prob fit02
python -B -X utf8 -m "$m.repeat" "$b/fit03_in"
python -B -X utf8 -m "$m.ship" hidden "$b/fit03" start
python -B -X utf8 -m "$m.verify" "$b/audit_fit03" fit03
python -B -X utf8 -m "$m.scale" "$b/scale01"
python -B -X utf8 -m "$m.factor" "$b/fit04_in"
python -B -X utf8 -m "$m.ship" hidden "$b/fit04" start
python -B -X utf8 -m "$m.effects" "$b/audit_fit04" fit04
python -B -X utf8 -m "$m.interact" "$b/view01" fit04
python -B -X utf8 -m "$m.audit" "$b/bank01" bank audit_fit02
python -B -X utf8 -m "$m.audit" hidden "$b/dk01" judge bank01
python -B -X utf8 -m "$m.audit" "$b/merged01" merge bank01 dk01
python -B -X utf8 -m "$m.study" "$b/reader02" response fit02 merged01 prob01
python -B -X utf8 -m scripts.experiments.tutor_admit.progress "$b/usage01" ledger
python -B -X utf8 -m pytest -q tests/test_tutor_forkread.py tests/test_tutor_transition.py
python -B -X utf8 -m "$m.handover" hidden "$b" check
```

读数时区分 prob01 的原始概率和 audit_fit03 的处理后概率。fit02 记录的 mode、best 和 kept 仅反映 topk 第一项，存在并列与惩罚差异。对照正式选择请读取 fit03/result/recheck.jsonl 的 chosen。study 比较续写时保留实际生成后缀。数学第 108 号强制分支并非所有人的普通前文。view01 的页面使用另一次拆分的实际重复读数。研究盲评只计原文，不是原版 Content。
