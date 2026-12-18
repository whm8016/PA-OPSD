# LongTutor 同题跨学生提示训练

入口为本目录 Python 模块。实际留档见[结果](../../../outputs/pa_opsd/tutor_transfer_20261216_r1/结果.md)、[训练审阅](../../../outputs/pa_opsd/tutor_transfer_20261216_r1/审阅.md)、[取材规则](../../../outputs/pa_opsd/tutor_transfer_20261216_r1/预注册.md)。研究导师产生的提示能否教会同一导师在别人的真实历史之后给出数学帮助。无特权教师，无线上检索，无回复改写。Codex 核算片段与错因，不是全自动学习。未接入正式 LongTutor Content 或封存评测。

## 路径和离线复核

从 D:/OPSD 执行。已有 run 中生成文件拒绝覆盖，复核用新目录名。输入为 tutor_lineage_20261216_r1 的 panel01、fit01、eval01、公开题卡和本地 Qwen 分词器。新训练使用上轮 live3。数据与模型不进入代码仓库。以下命令仅离线复算，不启动训练或裁判。示例最后四条复用归档标注，重算时须保证盲稿顺序、学生和原文相同。

```powershell
$b='outputs/pa_opsd/tutor_transfer_20261216_r1'
$m='scripts.experiments.tutor_transfer'
python -B -X utf8 -m "$m.exposure" "$b/panel_check"
python -B -X utf8 -m "$m.lessons" "$b/pool_check" pool capture02 judgements0.json
foreach ($stage in 'smoke02','phase01','phase02','phase03','fit01') {
  python -B -X utf8 -m "$m.audit" "$b/audit_check_$stage" $stage
}
python -B -X utf8 -m "$m.verify" "$b/verify_check" phase03 fit01
python -B -X utf8 -m "$m.blind" "$b/blind_check" phase03 fit01
if ((Get-FileHash "$b/blind_check/review.jsonl").Hash -ne (Get-FileHash "$b/blind01/review.jsonl").Hash) { throw "原稿变化，停止合并" }
python -B -X utf8 -m "$m.score" "$b/score_check" blind_check 标注.txt
python -B -X utf8 -m "$m.sensitivity" "$b/sensitivity_check" score_check verify_check
python -B -X utf8 -m "$m.view" "$b/view_check" score_check blind_check
```

## 实验执行顺序

以下为历史运行记录。接入先按北邮指南向用户核对当前端口。ship、access、retrieve、handover 限定这次核实的实例及目录。复跑前在新运行目录更新路径、上游摘要及主机核验，不复用旧作业号。Windows 监控用 hidden 入口和无窗口进程。每次开新阶段前核对同卡空闲，短批通过才运行正式组。

1. exposure 从旧实验实际训练提示和标签复核角色交叠。panel01 只将 train.jsonl 和 dev.jsonl 声明为远端输入。ship hidden "$b/capture02" start 在远端调用 run.sh 与 capture.py，零更新采集。保留失败的 capture01。
2. 只看每题前三人，写入 hints.json 和 judgements0.json，运行 lessons "$b/pool01" pool capture02 judgements0.json。按原词元边界取片段。lessons "$b/smoke02_in" smoke pool01 0 准备短批。ship hidden "$b/smoke02" start 后运行 audit "$b/audit_smoke02" smoke02。每条命令均在前面加 python -B -X utf8 -m "$m.模块名"，替换模块名。
3. lessons 为 phase01_in 准备 loop pool01 0。每次使用 ship hidden "$b/阶段名" start，回传后 audit 核验。仅比较上轮 34 人真实原稿，依次记录 judgements1.json 和 judgements2.json。用 pool phase01 judgements1.json、pool phase02 judgements2.json 生成 pool02、pool03，再以 loop pool02 1 phase01 和 end pool03 2 phase02 准备下一次更新。每轮重新核对模型与优化器状态。
4. controls "$b/fit01_in" phase01 phase02 phase03 生成三组训练单。ship 启动 fit01 时按 frozen、once、replay 依次从共同父代、空优化器开始。learn 的掩码只保留转移片段，按人取均值。部署时每人从普通公开输入直接生成。每个阶段按 retrieve hidden "$b/weights编号" 阶段名 组名 回传权重。handover hidden $b notify 只在本地远端摘要相同、GPU 和任务队列空闲时提醒用户。
5. 先运行 blind，按[复核规则](../../../outputs/pa_opsd/tutor_transfer_20261216_r1/复核约定.md)核对正文和引用历史，保存序号、代码、理由。score 和 sensitivity 做配对及聚类敏感性分析。view 生成离线对照页。评分口径为自定义复核，首句精确匹配不代表整段数学正确。固定诊断由上游输入决定。

补充复算对应模块为 trace、geometry、diagnostics 和 transitions。首个参数分别提供新建的输出目录。trace 和 geometry 无额外位置参数，diagnostics 另传 verify02，transitions 另传 score01。verify02 是本轮完整汇总目录。最终训练稿另记 judgements3.json，未用于选择检查点。
