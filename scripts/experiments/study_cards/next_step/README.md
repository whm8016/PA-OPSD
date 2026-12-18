# 在同题联合蒸馏中监督数学下一步

[运行目录](../../../../outputs/pa_opsd/next_step_20261216_r1/) · [事前比较](../../../../outputs/pa_opsd/next_step_20261216_r1/预案.md) · [方向条件](../../../../outputs/pa_opsd/next_step_20261216_r1/方向预案.md) · [复核约定](../../../../outputs/pa_opsd/next_step_20261216_r1/数学复核.md)。

[本轮结果](../../../../outputs/pa_opsd/next_step_20261216_r1/结果.md) · [逐题对读](../../../../outputs/pa_opsd/next_step_20261216_r1/逐题对读.html) · [自审](../../../../outputs/pa_opsd/next_step_20261216_r1/审阅.md)。追加排查按上一轮生成归档中的原始词元复算。实际运行目录内 verify_independent.py、compare_view.py、empty_history.py、empty_supervision.py 分别核对配对计数、生成本地对照、统计空历史表述、核对示范及直接梯度。复现需复制到新目录并保持相邻对照目录结构。每次保留原有读数，不覆盖原始回复。

[repair.py](repair.py) 只用于训练输入修订对照。项目根执行 `python -X utf8 -m scripts.experiments.study_cards.next_step.repair outputs/pa_opsd/next_step_20261216_r1/math/rollouts.jsonl outputs/pa_opsd/next_step_repair_NEW`。输入按 SHA 绑定现有 420 条记录。输出 manifest.json 及五个差异清单，按一基序号、ID 和角色给出替换后的完整词元。baseline 不改，gold 只改示范，teacher 只改教师备课，joint 同步，format 只修数学转义。后续须接入训练前的组装逻辑、重建掩码并重新采样在线草稿。当前尚未接到 run.py，不能直接拿差异文件当训练集。测试另含 tests/test_next_step_repair.py。

## 输入和模型

[prepare.py](prepare.py) 读取已核验的 grounded_opd_bupt_20261215_r1 训练输入、math_content_20261216_r1 的 112 道训练题来源记录以及 [actions.tsv](actions.tsv)。每行是训练当前题号、可计算的数值或数值序列、可直接说给学生的数学短句。算式只作本地验算，远端只接收对齐后的记录 ID、承接语和短句。不能把数值验算当成自然语言逻辑的形式化证明。现在覆盖 72 道训练题的 268 条记录。新题未命中自然跳过，未提供自动制标器。

[run.py](run.py) 沿用 grounded_opd 的固定 SFT 快照、公共卡、教师备课、学生在线采样、前向 KL、优化和输出。对有短句的样本，把原来 0.5 的完整示范 CE 拆为 0.25 完整示范和 0.25 短句，各路独立按有效长度平均，包括 EOS。承接语来自四个固定不含题意的过渡句，作为上下文，无直接预测损失。0.5 在线 KL 仍基于原部署输入。其他样本保持原损失。新增短句没有写入部署提示、历史卡、验证参考或教师前缀。

## 复现

在 D:/OPSD 运行。PYTHONPATH 含项目根和 .codex_tmp/diagnosis_probe_deps。固定 Python UTF-8，OMP、MKL、OPENBLAS 单线程。Windows 下训练、生成及评测经 Start-Process 隐藏启动，SSH 与 SCP 使用运行包内的 hidden.py 包装，传输子进程强制 CREATE_NO_WINDOW。下列为子进程的模块及参数。X 为含运行脚本、预案和复核约定的新目录，禁止重用已有输出。远端入口绑定了原运行实例和当时上一组任务，复跑须重新核对本人实例、上游任务和权重，调整启动检查并重测隐藏 SSH/SCP。

```powershell
$k='scripts.experiments.study_cards.next_step'
$x='outputs/pa_opsd/next_step_replay_NEW'
python -X utf8 -m "$k.prepare" "$x/prepare01"
python -X utf8 -m "$k.direction" $x "$x/direction01"
python -X utf8 -m pytest -q tests/test_next_step.py tests/test_next_directions.py tests/test_citation_alias_math.py
python -X utf8 "$x/build.py"
```

打包复用固定 SHA 的旧 train.tgz 和原 420/140 清单。设置端口后按顺序运行 hidden.py 日志名 子脚本 参数。传输先 transfer.py check、transfer.py push、window.py，再 transfer.py launch math_smoke 和 watch.py math_smoke。经确认 math_smoke/verified.json、audit.json、proof.json 通过后，按同样顺序换成 math。远端 run.sh 调用本模块，固定第一轮父代，短批后正式重新加载该父代。监控只轮询 PID、读取退出码、取回并校验，不启动训练。不要用查询超时推断远端退出。

[direction.py](direction.py) 以 [pairs.tsv](pairs.tsv) 构造新的成对题，不需要外部服务。direction_access.py pre 只传公开词元和程序，bind 指定已审核的两个同起点模型。smoke 后再 full。[probe.py](probe.py) 不更新参数，每个提示比较一对符号及中文运算词，另取每题型首对从助手起点自由生成。只传 inputs，不传解和组别标签。归档通过后，以 finish.py --check 对本人的该台实例查远端清单、显卡和队列，并在空闲时提醒用户手动释放。

```powershell
python -X utf8 -m "$k.review" dev $x "$x/dev_blind01"
python -X utf8 -m "$k.review" synthetic $x "$x/syn_blind01"
# 按约定复核 read.jsonl，写入 labels.tsv 和 labels.sha 后再解盲
python -X utf8 -m "$k.review" compare "$x/dev_blind01" "$x/dev_review01"
python -X utf8 -m "$k.review" compare "$x/syn_blind01" "$x/syn_review01"
python -X utf8 -m "$k.metrics" dev $x "$x/dev_stats01"
python -X utf8 -m "$k.metrics" directions $x "$x/direction_stats01"
python -X utf8 "$x/plan_models.py"
python -X utf8 "$x/grade_models.py" --check
```

数学复核是人工式单人阅读，最后两步只固定开发集待评清单及模拟协议。新增 Content 评分另需本轮授权。已知局限包括固定种子、开发集反复查看、短句文风与长度同时变化、相同题型覆盖不均、方向题只需单步运算。
