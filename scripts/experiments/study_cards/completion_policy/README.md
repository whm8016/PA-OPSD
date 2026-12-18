# 生成触及长度上限时按需换稿

2026 年 12 月 16 日，已完成。[预案](../../../../outputs/pa_opsd/completion_policy_20261216_r1/预案.md) · [结果及自审](../../../../outputs/pa_opsd/completion_policy_20261216_r1/结果.md)。

输入为 lesson_rank_20261216_r1/pack01 绑定的 6 组旧原文与各组 generate/responses.jsonl，评估阶段再接原始北邮账本。只用原始 token 数与末尾标点判定。每份最多 192 token，第二稿也占推理预算。候选均已生成，调用量是按需策略回放的预算估计。

在仓库根目录设置 PYTHONPATH 为仓库根和 .codex_tmp/diagnosis_probe_deps，OMP、MKL、OPENBLAS 各 1 线程。以下是 Windows 隐藏子进程的参数，输出与错误分别留档。沿用已有预案，子目录均须不存在。

```powershell
$m = 'scripts.experiments.study_cards.completion_policy'
$d = 'outputs/pa_opsd/completion_replay_NEW'
New-Item -ItemType Directory $d
Copy-Item outputs/pa_opsd/completion_policy_20261216_r1/预案.md $d
python -X utf8 -m "$m.freeze" "$d/freeze"
python -X utf8 -m "$m.evaluate" "$d/freeze" "$d/eval"
python -X utf8 -m pytest -q tests/test_completion_policy.py
```

freeze 只写逐人选择、预算、输入与代码哈希。evaluate 先验证绑定再复用原始分和失败回执，按同一缺分相消的原则输出四项、四项均分和独立总体分，所有 30 种有向二选一均保留。
