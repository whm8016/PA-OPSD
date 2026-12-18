# 仅重判步骤错误和迁移困难

2026 年 12 月 16 日。诊断单项离线复核。固定 Harness 先输出四类，若属于步骤错误或迁移困难，再按题面与历史的型态判别。此分支未通过独立于拟合的两批检查，不接入主入口。[结果和审阅](../../../../outputs/pa_opsd/transfer_gate_20261216_r1/结果.md)。

从仓库根目录运行。Python 依赖与 harness 相同，PYTHONPATH 包括 . 和 .codex_tmp/diagnosis_probe_deps，PYTHONHASHSEED 为 0，OMP、MKL、OPENBLAS 各一线程。以下为子进程参数，Windows 静默启动，标准输出与错误分别存入新目录。两步各用空路径，第二步只在第一步返回 complete 后运行。

```powershell
$m = 'scripts.experiments.study_cards.transfer_gate'
$d = 'outputs/pa_opsd/transfer_gate_replay_NEW'
New-Item -ItemType Directory $d
python -X utf8 -m "$m.trial" "$d/fit"
python -X utf8 -m "$m.evaluate" "$d/eval" "$d/fit"
python -X utf8 -m pytest -q tests/test_transfer_gate.py
```

trial 读取 gold_evidence_first/inputs_v1、harness_public_20261216_r1、harness_paired_20261216_r1 的 420 人五折和 base0 预测、harness_release_20261216_r2/public.jsonl 的两批部署决定。输出折外结果、系数、梯度、阈值和加载标签前的预测哈希。evaluate 先用删去全部查询的公开输入重算 280 人分数再接标签，分别报告四分类准确率、Macro-F1、召回、混淆和题簇区间。只有 P/T 的训练标签用于逻辑回归，四类用于折外选型。history 视图含新旧题相似度和二者的情境差，单独使用时也需要当前题。
