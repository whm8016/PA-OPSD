# LongTutor 同人真实讲解的替换收益

2026-12-16。实验入口为 replay.ps1，运行目录 [tutor_switch_20261216_r1](../../../outputs/pa_opsd/tutor_switch_20261216_r1/结果.md)。当前已完成本机 CPU 探针、闭式训练、七稿复核、六稿复用评分、五折重放和事后对照。无 7B 参数更新、GPU 或网络请求。依赖项目现有环境及归档，无法只凭本目录在空机器重建原始模型输出。

## 重跑

项目根目录，PowerShell 7，已安装 numpy、scipy、tokenizers、torch 及现有 step_guard 的依赖。使用隐藏进程，文件夹必须全新。默认重新组样，核对同题输入与原始文件后复用只读过程模型前向，再训练所有外部选择器。

```powershell
$directory = "outputs/pa_opsd/tutor_switch_" + (Get-Date -Format "yyyyMMdd_HHmmss")
$entry = "scripts/experiments/tutor_switch/replay.ps1"
$job = Start-Process -FilePath (Get-Command pwsh).Source -ArgumentList "-NoProfile -File $entry -Directory $directory" -WindowStyle Hidden -Wait -PassThru
$job.ExitCode
Get-Content "$directory/status.log"
```

在参数字符串末尾追加 -Reencode 可重做 CPU 前向，先跑 7 项再全量。该开关依赖已锁定的本地 Skywork 权重、上游读取器和 step_guard 缓存。默认复跑在 [replay02](../../../outputs/pa_opsd/tutor_switch_20261216_replay02/status.log) 完成。原运行分阶段做过完整前向，整套脚本的 -Reencode 分支未单独复跑。

## 数据和模块

- pack 从 lesson_rank_20261216_r1/pack01、tutor_handoff、tutor_patch 与原训练轨迹读取同题原稿和两份备稿，开发端从 tutor_digit 和 tutor_spill 原始生成记录读七稿。用 .codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json 校对输入与输出。input01 保存具体来源、原句、匿名复核清单和映射。
- [训练审核](../../../data/pa_opsd/tutor_switch_20261216/train_review.txt) 首行为匿名清单的 SHA256。标签 P 可执行且无显错，E 明确错，U 证据不足，D 后缀表示直接报答案。只把 P 计 1。原稿沿用 tutor_handoff 筛后标签。开发七稿另在 tutor_signal 的 pool01 和 joint01 取既有复核。六稿用 lesson_rank 原始文本及带协议校验的 bind。
- encode 只读取题面和讲解。probe01、encode01 保存配置、逐行 token 位置、分数和向量。六稿复用 step_guard_20261216_r1/encode01/dev 的对应行，23 个自然稿对另见其 score01。reuse 模块只核对和复制本次向量缓存。
- fit 先 short02 再 fit02。冻结初始行分，按训练集差向量均方根长度归一化，缩放 0.5。岭回归权重 0.25。每次只用已选反馈。输出 fits.jsonl、models.npz、七稿及六稿的选择与优势。adaptive 逐轮重算，frozen 固定首次更新后的排序，geometry 固定首次均值但重算后验协方差。其他对照见[训练约定](../../../outputs/pa_opsd/tutor_switch_20261216_r1/训练约定.md)。
- score 先核对 fit02 哈希再绑定文本评分。score02/metrics.json 的 summary 为人数，versus 为比例差，six 为四维均分。按人等权平均五个种子，再按题号整簇重抽一万次。audit 以原始参数重算梯度、选择和标签。cv 按题干分折，仅在各自训练折计算缩放和排序。cvprobe01 做首折首种子，cv01 跑全部。
- match 事后同预算比较，拆出强制换稿，重复打乱反馈 1,000 次。retain 用原稿做始终可取的后备。其四种正收益方法的最小人数为零，不能用 matched 行推断优劣。budget 另算固定数量的排名比较，含负优势。两种池分别取 13 和 14。输出各自 done.json 和逐人决定。
- view 生成离线 HTML。可用 `node scripts/experiments/tutor_switch/test_view.js "$directory/view02/换稿复核.html"` 验证所有控件状态。verify 对重建的 20 项产物核对散列或数值。compare 仅用于原实验同文并列的修复复核，依赖归档的 fit01 和 score01。
- 单项执行约定为 `python -X utf8 -u -m scripts.experiments.tutor_switch.模块名 运行根目录/子目录 [small或full]`。各子目录名和顺序以 replay.ps1 的 steps 为准。所有步骤继承隐藏启动和离线环境。单元测试用 `python -X utf8 -m pytest -q tests/test_tutor_switch.py`。
