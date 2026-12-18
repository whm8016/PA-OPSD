# 同一学生只改当前题号一位

2026 年 12 月 16 日，已完成 CPU BF16 零更新探针。[预案](../../../../outputs/pa_opsd/number_cause_20261216_r1/预案.md) · [结果和审阅](../../../../outputs/pa_opsd/number_cause_20261216_r1/结果.md)。

从仓库根目录运行，PYTHONPATH 包含 . 和 .codex_tmp/diagnosis_probe_deps，Windows 本机隐藏子进程，输出及错误独立留档。无需重新开机即可复核归档。新输入包传入已新建的实验目录，prepare 在其中新建 packet，依赖本地 tokenizer、lesson_rank/pack01、已核验旧训练权重、公开开发提示及 evidence_align 的固定基座清单。

```powershell
$m = 'scripts.experiments.study_cards.number_cause'
$d = 'outputs/pa_opsd/number_cause_20261216_r1'
python -X utf8 -m "$m.analysis" $d full "$d/stats_NEW"
python -X utf8 -m "$m.recheck" $d full "$d/stats_NEW" "$d/audit_NEW"
python -X utf8 -m pytest -q tests/test_number_cause.py
```

新实验另建目录，以 python -X utf8 -m "$m.prepare" $new 生成 packet.tgz。远端使用已核验的相同三份适配器，解包后核对 files.sha。CUDA_VISIBLE_DEVICES 置空，PYTHONPATH 为解包目录，OMP_NUM_THREADS 和 MKL_NUM_THREADS 为 6，OPENBLAS_NUM_THREADS 为 1。按归档 local_access.py 和 local_watch.py，原环境执行 python -u forward.py probe，回传后本地 python -X utf8 -m "$m.verify" $new probe 验证，再在同一目录执行 full 及对应回传验证。远端状态分别写入同名 .exit 和 .log。不要重复发起已启动任务。SSH/SCP 启动和监控均须按当前实例验证。

analysis 使用 verified.json 绑定的原始逐位全词表归一化概率，输出逐人及按题整簇区间。recheck 从原始值按另一种求和顺序独立复算。事后分解用 python -X utf8 -m "$m.decompose" $d "$d/decompose_NEW"，同时读取 full 与 stats01/paired.jsonl。它比较同一串数字的概率乘积变化，无教师训练或梯度。所有新子目录均须不存在。
