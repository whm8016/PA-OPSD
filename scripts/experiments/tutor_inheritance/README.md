# LongTutor 继承决策的回测和错误解释干预

本机从 D:/OPSD 执行。输入为 tutor_branch 和 tutor_transfer 的原始 LoRA、逐人记录、训练与复核日志。新实验归档在 [tutor_inheritance_20261216_r1](../../../outputs/pa_opsd/tutor_inheritance_20261216_r1/结果.md)。任何复跑都另建目录并复制预先约定和短批约定，不能覆盖旧结果。脚本中 PRE 和 PREV 是只读历史实验路径。

```powershell
$b='outputs/pa_opsd/tutor_inheritance_20261216_r1'
$m='scripts.experiments.tutor_inheritance'
python -B -X utf8 -m "$m.panel" "$b/panel01"
python -B -X utf8 -m "$m.policy" "$b/policy01"
python -B -X utf8 -m "$m.transfer" "$b/transfer01"
python -B -X utf8 -m "$m.readout" "$b/view01"
python -B -X utf8 -m "$m.pairs" "$b/pairs01"
python -B -X utf8 -m "$m.plan" "$b/probe02_in" probe
python -B -X utf8 -m "$m.cpu" "$b/cpu01"
python -B -X utf8 -m pytest -q tests/test_tutor_inheritance.py
```

panel 按学生、提示、原稿、预测和哈希复核，排除 16 名来源学生和 8 个题面。policy 穷举提名、确认和只读分组，分别留存九题和严格连通组各折决定。transfer 复算旧六步的固定 17 和开发子集 62，诊断不变。readout 显示未改动的所有候选原稿。pairs 仅接收完全来自同一学生同一版本的三个连续词元区间。cpu 的 logits 为人工随机数，不代表真实模型。

## GPU 入口状态

2026-12-16 北邮 21592 已完成。probe01 和 short01 是旧版，第二个短批分支梯度数值检查超限后中断。按词元展开计算 CE 后，使用下列 02 版。01 版保存的 ce 权重见 weights01，不合并评分。跨代入口另见 [续训](../tutor_continuation/README.md)。复现请保留原运行目录，使用新的独立目录并同步配置相应的路径限制。

```powershell
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/probe02" start
python -B -X utf8 -m "$m.audit" "$b/audit_probe02" probe02
python -B -X utf8 -m "$m.plan" "$b/short02_in" short
python -B -X utf8 -m "$m.ship" hidden "$b/short02" start
python -B -X utf8 -m "$m.audit" "$b/audit_short02" short02
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights02" short02 ce first delta shift
```

远端沿用 tutor_transfer 的 phase03/result/live 和初始启动环境、phase01 的 engine.py、learn.forward，worker.py 在装载前显式设置新起点和哈希。零更新及真实短批分别核验同批生成、标签、移位和更新，输出原文供本地人工审核。没有调用 API 的代码。结束后仍须按指南核实 GPU、任务、队列和权重回传，用户在网页控制实例。
