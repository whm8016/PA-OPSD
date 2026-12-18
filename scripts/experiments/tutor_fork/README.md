# LongTutor 7B 同一生成前文的列式分歧

[D 盘运行记录](../../../outputs/pa_opsd/tutor_fork_20261217_r1/结果.md)。原运行在 D:/OPSD。每个模块第一个参数必须是新的输出目录。复算读取已归档上游和原阶段，不会重新评分或上传数据。

```powershell
$b="outputs/pa_opsd/tutor_fork_20261217_r1"
$m="scripts.experiments.tutor_fork"
foreach ($step in @("bank","evidence","coverage","paired","controls","view","generalize","blind","temporal","recency","quota")) {
    python -B -X utf8 -m "$m.$step" "$b/${step}_recheck01"
    if ($LASTEXITCODE -ne 0) {throw $step}
}
python -B -X utf8 -m pytest -q tests/test_tutor_fork.py
```

- bank 核验 tutor_transfer、tutor_branch 与 tutor_continuation 的 18 份训练池输出，按学生和词元去重，对同人同提示的输出找共同前文。bank01 因旧批次缺 82 号停下，bank02 保留分母差异并逐文件列出覆盖。evidence 仅对首个不同词元本身为二元运算符的情形核对，读取旧权重与真实梯度日志，不扫描开发和封存回复。
- coverage 检查 tutor_branch/drop01 两步训练 9 组共 72 个学生位置。paired 做同一学生本人损失开关，controls 对比同批另三人，view 生成逐对原稿。沿用旧 impact02 的整稿判定，存疑保留分母。generalize 使用已有的 20 对分歧核对取消单项训练的分支变化。blind 取两份反馈名单交集，原文从 blind01/blind.jsonl 遮蔽代次复核，按序录入 temporal_marks.json。temporal 仅从过去的稿子更新配对。recency 和 quota 追加同预算事后对照。
- 7B 入口调用下面的分阶段命令。先核对当前实例地址、端口，更新本轮绑定。每次重试重建目录并重核依赖。端口和账户绑定只对历史运行有效。ship 以隐藏方式运行并使用独立目录。run.sh 关闭自动关机，worker.py 复用上轮 engine 和 learn.forward。回传后用 audit 校验 SHA-256、同题公开输入、全部输出词元和真实梯度。probe 先用 review01 读取四份交叉原稿，按模型和符号核对完整方程，记录原稿文件指纹和 valid_equation 布尔列表。仅在 audit_probe01/passed.json 的 crossed 成立后允许 short。短批各臂权重另用 retrieve 隐藏回传并核验。
```powershell
python -B -X utf8 -m "$m.plan" "$b/probe01_in" probe
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.ship" hidden "$b/probe01" start
python -B -X utf8 -m "$m.audit" "$b/review01" probe01
# 完成逐稿审核并落盘 probe01_review.json 后
python -B -X utf8 -m "$m.audit" "$b/audit_probe01" probe01
# 仅通过时，且有当前 GPU 使用确认
python -B -X utf8 -m "$m.plan" "$b/short01_in" short
python -B -X utf8 -m "$m.ship" hidden "$b/short01" start
python -B -X utf8 -m "$m.audit" "$b/audit_short01" short01
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights01" short01 pair token equation legacy
```

参考 [试验约定](../../../outputs/pa_opsd/tutor_fork_20261217_r1/方案.md)。已实现的条件式后续入口与实际运行状态分开。未授予语义裁判或封存访问，全部离线检查不调用 API。

真实短批后的核验如下。weights 使用本机 FP64 读取实际回传矩阵。direct01/blind.jsonl 同人同文去重，隐藏所属组与模型，按题录入 direct_marks.json 后才能从 links 还原。运行情况和限制见 [审阅](../../../outputs/pa_opsd/tutor_fork_20261217_r1/审阅.md)。

```powershell
python -B -X utf8 -m "$m.weights" "$b/weights_check01" weights01 short01
python -B -X utf8 -m "$m.deployment" "$b/direct01" blind short01
python -B -X utf8 -m "$m.deployment" "$b/direct_score01" score direct01
```

新增独立复核和本地原文页，执行下列两条。verify 逐题重读回传、与历史判定按同人同文对账。show 包含普通输入和完整原稿。handover 在回传审核与空闲检查后才触发提醒。

```powershell
python -B -X utf8 -m "$m.verify" "$b/verify_recheck01"
python -B -X utf8 -m "$m.show" "$b/show_recheck01"
```
