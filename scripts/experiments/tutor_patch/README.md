# LongTutor 导师错句的局部修正与定位

[主结果](../../../outputs/pa_opsd/tutor_patch_20261216_r1/结果.md) · [方法审阅](../../../outputs/pa_opsd/tutor_patch_20261216_r1/审阅.md) · [三组正文](../../../outputs/pa_opsd/tutor_patch_20261216_r1/view01/同题三稿.html) · [作者改动](../../../data/pa_opsd/tutor_patch_20261216)

## 原料和边界

依赖 tutor_handoff_20261216_r1 的 pack02、原始句段核算、旧 Content 及上游 LongTutor 包，grounded_opd_bupt_20261215_r1 的 uniform 生成，tutor_operation_20261216_r1 的旧稿核算及 plan_bridge_20261216_r1 四组新增回复。使用已归档 tokenizer、numpy、scipy、scikit-learn、openai、tokenizers。所有训练都是 CPU 线性打分器。开发学生改稿仅作评测，训练端没有开发改稿或打分。模型只读题面和导师原稿，部署需要拿到全文。运行从 D:/OPSD 开始，保持原目录结构和 PYTHONOPTIMIZE 关闭。

- prepare.py 从前次标记的 38 个首错原稿出发。changes.json 每项为从 1 开始的固定开发序号、类别、改动范围、核算依据及多组原文、纠正、保错改述。严格保留命中跨度以外的原文，包含换行和已有残句。生成的三组清单与评分输入 SHA-256 绑定。
- judge.py 只服务已授权的单次 114 份清单，关联北邮、清单摘要、桌面静默子进程以及 125 个请求名额。已全部完成。本轮授权不能复用于其他任务，复核只运行 score.py，从保存的原始响应离线重放原函数和请求摘要，不加载凭据。
- locate.py 与 analyze.py 对应未校正 79 稿，clean.py 与 rescore.py 对应 77 稿重新编号敏感性。最终 stable.py 与 stable_score.py 排除两个不可靠标签，同时保留训练原序号打散方式。目标为首错分高于已确认前文和零分空项，或无错稿空项高于任一段。每稿每轮一个负例，先用完再重复，每稿同权。只在第三轮形成逐轮与冻结的分歧。
- train.json 是 43 条训练局部对照。首列为训练稿从 0 开始的序号，后面是原短语、修正、保错改述，仅在标记首错句段替换。contrast.py 重用原始句段切分并调整偏移，分别训练一对或两对的偏好模型。未训练纠错生成器。null.py 按训练题共同翻转两个配对方向并重新拟合。transfer.py 用已有真实稿盲排。bridge.py 只读另外四组新生成的旧归档，bridge_null.py 核对输入并复用同组 500 个符号向量重训。
- audit.py 重建文本、复算原分、检查负例和首轮匹配，比较重复执行产物。view.py 生成无网络依赖的 HTML，原文可能有错，请勿直接当作学生示范。

## 复算

以下为本机已完成各阶段的调用形式，先新建同级目录，将原运行中的约定文件复制到新目录。复用已归档的原始数据和标签，保留原有文件不动。复跑核心计算时各阶段目录必须全新。评分单独指向原运行，读其已经完成的账本。原运行通过静默进程执行并分别留存日志。以下没有发出新请求或启动 GPU 的步骤。

```powershell
$src = 'outputs/pa_opsd/tutor_patch_20261216_r1'
$x = 'outputs/pa_opsd/tutor_patch_replay_NEW'
$m = 'scripts.experiments.tutor_patch'
$env:PYTHONPATH = "$(Get-Location);$(Get-Location)/.codex_tmp/diagnosis_probe_deps"
$env:CUDA_VISIBLE_DEVICES = ''
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
New-Item -ItemType Directory -Path $x -ErrorAction Stop
Copy-Item "$src/*约定.md","$src/校正.md","$src/追加复核.md" -Destination $x
python -X utf8 -m "$m.prepare" "$x/prep01"
python -X utf8 -m "$m.stable" "$x/stable_short01" short
python -X utf8 -m "$m.stable" "$x/stable01"
python -X utf8 -m "$m.stable_score" "$x/stable_score01"
python -X utf8 -m "$m.contrast" "$x/cshort01" short
python -X utf8 -m "$m.contrast" "$x/cfit01"
python -X utf8 -m "$m.contrast" "$x/caudit01" "$x/cfit01"
python -X utf8 -m "$m.null" "$x/null01"
python -X utf8 -m "$m.transfer" "$x/transfer01"
python -X utf8 -m "$m.bridge" "$x/bridge01"
python -X utf8 -m "$m.bridge_null" "$x/bn01"
python -X utf8 -m "$m.score" "$src/recount01"
python -X utf8 -m "$m.audit" "$src/audit02"
python -X utf8 -m "$m.view" "$src/view02"
python -X utf8 -m unittest discover -s tests -p "test_tutor_patch.py" -v
```

原运行下可查各阶段同名日志、配置、每稿选择及评分。审计与可视化入口固定读取当前归档的稳定版本，不从输出目录名猜测最新结果。新增复跑须相应更换已用过的目录名。
