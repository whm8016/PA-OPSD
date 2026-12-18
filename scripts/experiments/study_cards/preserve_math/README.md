# 纠错与正确步骤的保留

[预案](../../../../outputs/pa_opsd/preserve_math_20261217_r1/预案.md) · [分类与证据核验](../../../../outputs/pa_opsd/preserve_math_20261217_r1/检索与分类.md)

在项目根目录使用既有 Python 环境。新运行更换输出目录，所有阶段拒绝覆盖。本目录保留首次运行的固定路径。输入为 batch_cross 的 spans01 和 panel01，联合 42 权重来自 grounded_opd_bupt 的 uniform。spans 使用固定的 16 个历史错误和 16 个正确数学片段。分类与检索分支只读固定公开输入与归档，不接入 7B。

~~~powershell
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS='1'
$m='scripts.experiments.study_cards.preserve_math'
$r='outputs/pa_opsd/preserve_math_20261217_r1'
python -X utf8 -m "$m.panel" panel01
python -X utf8 -m "$m.overlap" overlap01
python -X utf8 -m "$m.evidence" baseline01 parent
python -X utf8 -m "$m.coverage" coverage01
python -X utf8 -m "$m.fuse" fuse01
python -X utf8 -m "$m.score_fuse" score_fuse01
python -X utf8 -m "$m.order" order01
$env:PYTHONPATH='.;.codex_tmp/diagnosis_probe_deps'
python -X utf8 -m "$m.diagnosis" diagnosis01
python -X utf8 -m "$m.score_diag" score_diag01
python -X utf8 -m pytest -q tests/test_preserve_math.py
~~~

diagnosis 读取 420 人版 harness_paired 和 transfer_gate 的已核实模型，复算两个开发批次的原前缀及二分类方向，先保存 blind.jsonl 后接参考。fuse 读取原始历史和 harness_release 的公开输出，独立冻结位置再评分。复核报告见上。以上均无新裁判请求。

北邮先核对接入信息。ship 只针对已核实的实例，实际运行采用隐藏窗口。Windows 不直接在前台启动训练、推理或回传进程。下例是当前归档的进程参数，重跑每次使用新路径。监控实际启动 SSH、SCP 及后台 Python 均设置无窗口标志。查看 access.jsonl、阶段日志和 returned.json。已有 launch.json 但监控中断时用 watch 续接，禁止重复 start。

~~~powershell
function Invoke-PreserveStage($StageName,$Operation) {
    Start-Process -WindowStyle Hidden -FilePath (Get-Command python).Source -ArgumentList "-X utf8 -u -m $m.ship hidden $r/$StageName $Operation" -RedirectStandardOutput "$r/$StageName.$Operation.log" -RedirectStandardError "$r/$StageName.$Operation.err" -Wait
}
Invoke-PreserveStage check01 check
Invoke-PreserveStage smoke01 start
python -X utf8 -m "$m.audit" audit_smoke01 smoke01
# 真实短批核验通过后
Invoke-PreserveStage fit01 start
python -X utf8 -m "$m.audit" audit_fit01 fit01
python -X utf8 -m "$m.trajectory" trajectory01
python -X utf8 -m "$m.evidence" evidence01 fit01
python -X utf8 -m "$m.compare" compare01
# 匿名判读 compare01/blind.jsonl 并保存 marks.json 后
python -X utf8 -m "$m.results" results01
~~~

learn 调用 batch_cross.objective 和 pivot_math.learn，实际计算为每步 4 个订正段与 4 个保留段。两组均执行后者的前向和反传，仅系数为 0 或 1。冻结快照只作核验。推理调用固定的 engine.infer，贪心生成，每批 16 人，最多 192 个词元。训练原文重放与开发自由输出分开保存。audit 核对模型、位置、梯度、权重、快照与无特权输入。诊断单项离线复核，引用以可见旧题号且只引明确答对异题为准。数学判读沿用 P、E、D、U，含图者保留但不判数学。results 按当前题聚类，计算增减、置信区间和成簇符号翻转。禁止将这些本地统计作为官方 Content。
