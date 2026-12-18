# 由训练题检索数学讲解动作

2026-12-16。CPU 拟合、原卡输出、控制实验和离线审阅已完成。[结果](../../../../outputs/pa_opsd/step_transfer_20261216_r1/结果.md) · [审阅](../../../../outputs/pa_opsd/step_transfer_20261216_r1/审阅.md) · [140 人逐题](../../../../outputs/pa_opsd/step_transfer_20261216_r1/view01/从旧题到下一步.html)。尚无本轮语义分。没有替换写作主入口。

仓库根目录运行。环境使用本机 Python，PYTHONPATH 含仓库根和 .codex_tmp/diagnosis_probe_deps，固定 PYTHONHASHSEED=0、OMP、MKL 与 OPENBLAS 各 1 线程。Windows 训练和生成用 Start-Process -WindowStyle Hidden，逐步核对退出码并独立重定向输出和错误。以下给出各子进程的模块和参数。

```powershell
$m = 'scripts.experiments.study_cards.step_transfer'
$p = 'outputs/pa_opsd/lesson_rank_20261216_r1/pack01'
$r = 'outputs/pa_opsd/step_transfer_replay_NEW'
New-Item -ItemType Directory $r
python -X utf8 -m "$m.metric" $p "$r/probe01" --probe
python -X utf8 -m "$m.metric" $p "$r/fit02"
python -X utf8 -m "$m.public" $p "$r/input02"
python -X utf8 -m "$m.policy" "$r/input02/public.jsonl" "$r/fit02/model.json" "$r/write04"
python -X utf8 -m "$m.controls" $r "$r/controls02"
python -X utf8 -m "$m.stable" $r "$r/stable03"
python -X utf8 -m "$m.review" $r "$r/review02"
python -X utf8 -m "$m.math_check" $r "$r/math01"
python -X utf8 -m "$m.view" $r "$r/view01"
python -X utf8 -m "$m.queue" $r
python -X utf8 -m unittest discover -s tests -p test_step_transfer.py -v
```

单独部署只运行 policy。输入每行包含 public 两条公开消息、base 原写作回复，可选 id。输出 responses.jsonl 内含 content 和 trace，标明保留原因、训练来源、匹配分和采纳的记录。部署需配套使用与模型哈希相同的 actions.py 和 metric.py。review 与 math_check 是特定开发集上的非盲审阅脚本，不可用作新题自动评分器。

queue 对应冻结的 49 份回复，按哈希校验，不发起请求。归档目录 grade02.py --check 在本地走官方函数，模拟回执。正式 Content 请求需要当轮单独授权。scores 模块仅读取已经完成的回执并按官方脚本再次解析，复用旧分、保留失败和 140 人全分母，四维均分与独立总体分分开，按题重采样。
