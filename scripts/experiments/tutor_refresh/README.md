# LongTutor 新错稿与固定经验等预算对照

[方案](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/预注册.md) · [论文边界](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/论文与开题.md) · [复核依据](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/复核依据.md) · [审阅](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/审阅.md)

## 变量

在上一轮 tutor_claim 的共同起点及八人训练原稿上，固定父代权重和训练次序。第二轮以两个有证据的最新错误替换同长度的原负段。第三轮再使用一个新错误，对应 refresh。once 停止替换，但继续训练。所有对照复用原训练权重，在本轮重新读出。普通输入包含原先固定预测和可引用的历史，评测时模型无特权输入、无后处理。使用 LongTutor 项目固定数据。此为独立训练可行性实验。没有官方 Content 或自动技能验证。

## 可直接运行的本机复算

从 D:/OPSD 启动项目 Python，需本地的旧实验、分词器、torch、safetensors。下例使用全新目录，同一输出名只能执行一次。score 和 view 读原始 blind01、score01，verify 读原始 view01。review01 为事后解释用的原始词元比对，不参与筛选。只重算已有证据，无 GPU、无外部评分。

```powershell
$m='scripts.experiments.tutor_refresh'
$b='outputs/pa_opsd/tutor_refresh_20261217_r1'
python -B -X utf8 -m pytest -q tests/test_tutor_refresh.py
python -B -X utf8 -m "$m.diagnosis" "$b/diagnosis_recheck01"
python -B -X utf8 -m "$m.explain" "$b/review_recheck01" before
python -B -X utf8 -m "$m.branches" "$b/branches_recheck01"
python -B -X utf8 -m "$m.audit" "$b/audit_recheck01" fit01
python -B -X utf8 -m "$m.explain" "$b/effects_recheck01" after
python -B -X utf8 -m "$m.blind" "$b/blind_recheck01" fit01
python -B -X utf8 -m "$m.score" "$b/score_recheck01"
python -B -X utf8 -m "$m.view" "$b/view_recheck01"
python -B -X utf8 -m "$m.verify" "$b/verify_recheck01"
```

## 北邮已执行入口

以下为阶段命令记录。重跑前确认当前接入信息、更新路径绑定并另建实验目录。预案、binding.json、review2.json 为先决输入。review2 所绑定的是同第一轮检查点的观察轨迹。必须检查第二轮全等，否则终止。接入、传输、回传和监控的 hidden 入口在无窗口子进程内运行。每阶段日志单独重定向到实验目录。原始命令分开执行，核对通过再前进。远端不会自动停止或关机。

```powershell
python -B -X utf8 -m "$m.access" hidden "$b/access01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
python -B -X utf8 -m "$m.plan" "$b/short01_in" short
python -B -X utf8 -m "$m.ship" hidden "$b/short01" start
python -B -X utf8 -m "$m.audit" "$b/audit_short01" short01
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights01" short01 refresh
python -B -X utf8 -m scripts.experiments.tutor_claim.weights "$b/check_short01" weights01 short01
python -B -X utf8 -m "$m.plan" "$b/fit01_in" fit
python -B -X utf8 -m "$m.ship" hidden "$b/fit01" start
```

远端入口为 run.sh 和 worker.py。ship 将同一份 tutor_claim/worker.py 以 core.py 发送，另带 tutor_claim/loss.py、tutor_transfer 的 engine 和 learn、tutor_repair/task.py。训练第 4 步后写入 request.json，日志出现 WAIT_REVIEW，限时 960 秒。此时从另一个无窗口入口运行下列步骤。收到八人真实原文后检查题号、正误、实际可见证据、前文和边界，再做 review3.json，不得凭旧预期构造新稿。该文件格式与 review2 相同，轮数为 3，sha 必须等于 request 中散列，notes 逐人列理由，edits 为要替换的 i、slot、零起算 start 和与实际词元匹配的 target。无可核实替换时保留空 edits。程序按实际生成的原始词元等长截取。send 再取回并验证后通过同一文件系统硬链接原子提交。

```powershell
python -B -X utf8 -m "$m.review" hidden "$b/read01" fit01 read
python -B -X utf8 -m "$m.review" hidden "$b/send01" fit01 send
```

正式作业成功回传后执行以下步骤。先核实审计和权重，再交接。handover 在确认无其他任务、GPU 已空闲时才发桌面提醒。盲审读取 pending.jsonl 和 people.jsonl，依据本机事前核算及旧口径为每个新稿号给一个代码和理由写入 marks.json。reuse.json 复用同一学生完全同文的旧分。冻结判定后才能读取链接表及计分。

```powershell
python -B -X utf8 -m "$m.audit" "$b/audit_fit01" fit01
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights02" fit01 refresh once
python -B -X utf8 -m scripts.experiments.tutor_claim.weights "$b/check_fit01" weights02 fit01
python -B -X utf8 -m "$m.handover" hidden "$b" notify
python -B -X utf8 -m "$m.explain" "$b/effects01" after
python -B -X utf8 -m "$m.blind" "$b/blind01" fit01
python -B -X utf8 -m "$m.score" "$b/score01"
python -B -X utf8 -m "$m.view" "$b/view01"
python -B -X utf8 -m "$m.verify" "$b/verify01"
```

每组原开发 24 人与新增 15 人分开做同人配对。合格、具体联系、当前题错、历史错、无据归因的代码定义复用 tutor_separate.score。每个 pairs 项的 plus 指连续换稿独有，minus 为对照独有，对错误指标 plus 是新增错误。train 单列。verify 独立核对每份生成、同文旧判定、配对得失及双侧精确 p 值，并解析 HTML 确认所有全文齐全。

## 已完成的输出

[结果](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/结果.md) · [逐人查看与切换对照](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/view01/逐人核对.html) · [第 5 步的单一变化](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/footprint01/report.json) · [独立复算](../../../outputs/pa_opsd/tutor_refresh_20261217_r1/verify01/check.json)

额外定位命令为 `python -B -X utf8 -m "$m.footprint" "$b/footprint_recheck01"`。按 student、step 和原始词元核对两分支，包含对第 4 步状态和第 5 步其他样本的一致性检查。
