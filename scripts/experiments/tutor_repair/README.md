# LongTutor 真实历史中的引用自训练

2026-12-16。状态为已跑通真实短批、正式训练、固定开发与三组 Content。主结果见[结果](../../../outputs/pa_opsd/tutor_repair_20261216_r1/结果.md)和[方法审阅](../../../outputs/pa_opsd/tutor_repair_20261216_r1/审阅.md)。主终点为 134 名有异题成功记录者在两种顺序下首引均有支持。非官方端到端分数。开发全体 140 人另报。

## 在本机重算

从 D:/OPSD 执行。换新尾缀避免覆盖。读取归档，不联网，不生成模型回答，不请求裁判。measure、claims、matched 依赖原始 gold_evidence_first/inputs_v1、harness_cross_20261216_r1 和本次 panel02、read01。locality 和 viewer 按原实验内的目录读取已核验的统计和打分。validate 核对归档的最终 HTML 及复查清单。

```powershell
$m = 'scripts.experiments.tutor_repair'
$o = 'outputs/pa_opsd/tutor_repair_20261216_r1'
python -X utf8 -m pytest -q tests/test_tutor_repair.py tests/test_tutor_loop.py
python -X utf8 -m "$m.audit_pairs" $o "$o/selection_recheck"
python -X utf8 -m "$m.measure" $o "$o/scores_recheck"
python -X utf8 -m "$m.claims" $o "$o/claims_recheck" trained
python -X utf8 -m "$m.matched" $o "$o/pairs_recheck" trained
python -X utf8 -m "$m.content" $o "$o/content_recheck"
python -X utf8 -m "$m.locality" $o "$o/locality_recheck"
python -X utf8 -m "$m.roles" $o "$o/roles_recheck"
python -X utf8 -m "$m.viewer" $o "$o/view_recheck.html"
python -X utf8 -m "$m.validate" $o "$o/check_recheck"
```

## 训练路径

仅作复现说明。新运行须有同版基座、共享目录中的 grounded_opd_bupt_20261215_r1/uniform/adapter、项目环境、对应 SSH 配置及空闲设备。prepare 按 420/140 原划分读 grounded_opd_bupt_20261215_r1/panel01/inputs 与 uniform/rollouts.jsonl，写本轮分块、清单和公开输入。复跑在新目录放入同版预注册。核对实例、校验包及短批回执后再逐段运行。每段分别执行 start、watch、get、verify，任何失败保留目录并停查。smoke02 真更新 1 步，fit01 正式，read01 零更新。每段沿 run.sh 调用 runner.py，结果在对应段的 result，模型文件在 fit01/result 的各组代目录。传输用 hidden，远端不关机。

```powershell
$r = 'outputs/pa_opsd/tutor_repair_20261216_r2'
New-Item -ItemType Directory -Path $r -ErrorAction Stop
Copy-Item -LiteralPath "$o/预注册.md" -Destination $r
python -X utf8 -m "$m.prepare" "$r/panel02"
python -X utf8 -m "$m.transport" hidden $r smoke02 check
$stage = 'smoke02'
foreach ($action in 'start','watch','get','verify') {
    python -X utf8 -m "$m.transport" hidden $r $stage $action
    if ($LASTEXITCODE -ne 0) { throw "检查 $stage $action" }
}
```

复核 smoke02/verified.json 后把 stage 换成 fit01 单独运行循环，再按同样方式运行 read01。不要重跑已经写入的阶段。review.py 用真实生成重建损失位置。audit_pairs.py 复核选样。语义评分另需当轮授权。原归档 grade.py 与 stage_scores.py 对三组原顺序逐条核验、计数、去重和复用；本轮调用已结束。归档的 content.py 只读取已存评分。
