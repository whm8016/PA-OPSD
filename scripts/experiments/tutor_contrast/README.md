# LongTutor 跨代经验的异题验证

从训练池同一学生、同一公开输入下旧正确步骤与新错误步骤提炼经验，检验冻结 7B 的教师回复。运行目录为 [tutor_contrast_20261217_r1](../../../outputs/pa_opsd/tutor_contrast_20261217_r1/结果.md)。完整原稿仅限项目内复核。各命令输出目录须新建，保留原有回传，勿覆盖。复算在 D:/OPSD 下运行。

```powershell
$b = "outputs/pa_opsd/tutor_contrast_20261217_r1"
$m = "scripts.experiments.tutor_contrast"
python -B -X utf8 -m "$m.regressions" "$b/census_recheck01"
python -B -X utf8 -m "$m.audit" "$b/recheck_probe01" probe01
python -B -X utf8 -m "$m.audit" "$b/recheck_trial02" trial02
python -B -X utf8 -m "$m.exposure" "$b/exposure_recheck01"
python -B -X utf8 -m "$m.score" "$b/score_recheck01"
python -B -X utf8 -m "$m.verify" "$b/verify_recheck01"
python -B -X utf8 -m "$m.view" "$b/view_recheck01"
python -B -X utf8 -m pytest -q tests/test_tutor_contrast.py
```

- 上游为 tutor_lineage 的 420 人及固定开发名单，tutor_transfer 的 phase03 原稿、tutor_continuation 的 34 名反馈学生和三轮同人原稿及最终 LoRA。regressions 仅索引审阅过的明确反例，不自动判错。exposure 按实际接受更新的人追溯当前题与可见历史的题号及规范化题干。
- plan 的参数依次是运行子目录和 probe 或 trial。输入清单、预注册和生成代码以 SHA-256 锁定。ship hidden 在已核验的北邮实例上用 run.sh 调用 worker，禁止自动关机。probe01 核对 16 人普通回复并生成 15 条经验。trial01 等卡时 SSH 失败，trial02 使用相同输入重试。脚本的实例、旧权重及路径绑定原运行，另跑须按接入指南重新核验、另建目录、同步改绑定，不能直接复用旧端口或旧回执。
- 原运行分阶段命令如下。首次 access01 和 check01 需按接入指南完成，进入 trial 前先保存人工经验核对 skill_review.json。每次返回查 returned.json、日志和哈希，不能把启动进程的退出状态视作模型成功。
```powershell
python -B -X utf8 -m "$m.plan" "$b/probe01_in" probe
python -B -X utf8 -m "$m.ship" hidden "$b/probe01" start
python -B -X utf8 -m "$m.audit" "$b/audit_probe01" probe01
python -B -X utf8 -m "$m.plan" "$b/trial02_in" trial
python -B -X utf8 -m "$m.ship" hidden "$b/trial02" start
python -B -X utf8 -m "$m.audit" "$b/audit_trial02" trial02
```
- trial02/result/teacher.jsonl 保存每组完整输入。审阅时只打开 audit_trial02/blind.jsonl 和 trial02_in/targets.jsonl，按学生和相同回复去重。每个 j 在 validation_marks.json 写入代码及理由，完成后才用 links.jsonl 还原组别。O 为联合通过，M 数学错误，A 无依据地断言学生的具体解法，H 引错历史，D 代答，U 无可执行步骤，+ 记录具体历史联系。无引用可通过。首句引用单独调用旧 truth 函数，必须匹配约定句式、题号和对错。score 记录全部分母、配对变化和逐条准入，verify 复核回传文本和分母。view 生成独立本地 HTML。
- 只含教师零更新探针与正式生成，禁用评分 API。没有改写任何分组的输出。普通学习者输入包含固定的诊断预测和策略，没有学生参数更新、Content 或官方得分。

实际批量见 [effective.json](../../../outputs/pa_opsd/tutor_contrast_20261217_r1/receipt01/effective.json)。用 python -B -X utf8 -m "$m.receipt" "$b/receipt_recheck01" 复核。用 python -B -X utf8 -m "$m.sensitivity" "$b/sensitivity_recheck01" 复算解盲后的敏感性检查。
