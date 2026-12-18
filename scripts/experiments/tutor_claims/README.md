# LongTutor 旧题表述核验与学生间对照

[本轮归档](../../../outputs/pa_opsd/tutor_claims_20261216_r1/) · [已有模型核验](../../../outputs/pa_opsd/tutor_claims_20261216_r1/历史核验.md) · [两学生逐题查看](../../../outputs/pa_opsd/tutor_claims_20261216_r1/学情与误夸.html) · [训练约定](../../../outputs/pa_opsd/tutor_claims_20261216_r1/训练预注册.md) · [读出补充](../../../outputs/pa_opsd/tutor_claims_20261216_r1/补充预案.md)

[最终报告](../../../outputs/pa_opsd/tutor_claims_20261216_r1/结果.md) · [700 份自由回复复核](../../../outputs/pa_opsd/tutor_claims_20261216_r1/原卡逐人复核.html)。本轮 20 组旧回复与 7B 正式训练、末态对照已完成。训练前本地窄版随机初始化 Qwen2 检查只验证代码。7B 各阶段以实际运行目录、exitcode 和 verified.json 为准。没有语义评分入口。下列命令在 D:/OPSD 中执行。已有输出会拒绝覆盖，复查时用新目录。

## 本地复核

```powershell
$m = 'scripts.experiments.tutor_claims'
$p = 'outputs/pa_opsd'
$o = "$p/tutor_claims_20261216_r1"
python -X utf8 -m "$m.archive" $p "$o/archive_check"
python -X utf8 -m "$m.grade_audit" $o "$o/join_check"
python -X utf8 -m "$m.crosses" $p "$o/cross_check"
python -X utf8 -m "$m.precheck" $o "$o/token_check"
python -X utf8 -m "$m.local_step" "$o/cross01" "$o/cpu_check"
python -X utf8 -m "$m.view" $o "$o/view_check.html"
python -X utf8 -m pytest -q tests/test_tutor_claims.py tests/test_tutor_repair.py
```

archive 只读取已经有北邮同协议成绩的 20 组回复，先按 140 人对齐并逐 token 核验，在有重复全文时保留所有来源。grade_audit 对锁定 archive01/inspect.jsonl 及代码表逐一核查，未标出的为表扬，代码再次核验关键词。view 默认读取 archive01、join01 和 cross01。crosses 从固定的 sft_legacy、dev_prompts、grounded_opd_bupt 的 sft420 原卡和 tutor_repair 开发原卡构建真实交叉记录。严禁加入封存集。precheck 对 cross01 独立复读真实历史与本机已核实的基座分词器。local_step 在 CPU 使用同样的四格输入和目标，从固定版本 runner.py 仅替换设备与自动精度，训练窄版 28 层 Qwen2，两种损失各两步。随机网络的输出没有教学含义。

## 北邮 7B

通过 transport hidden 调用 SSH/SCP。固定 runner.py 和 task.py 取自相邻 tutor_repair 目录，保持原文件不变。模型基座、训练环境和起点复用已验证的 grounded_opd_bupt_20261215_r1。包中只有公开卡、ID、清单、训练约定与代码，完整历史、分数和参考正文保持在本机。engine 负责初始化及保存初始通用环境 config.json，其中旧版 prefix、views 和 batch 属于之前的运行模板。实际训练参数读 train.py 的 run.json、每步 examples 与 updates，不把旧模板字段当本次训练配置。

```powershell
$stage = 'confirm01'
python -X utf8 -m "$m.transport" hidden $o $stage check
python -X utf8 -m "$m.transport" hidden $o $stage queued
python -X utf8 -m "$m.transport" hidden $o $stage watch
python -X utf8 -m "$m.transport" hidden $o $stage get
python -X utf8 -m "$m.verify" $o $stage
python -X utf8 -m "$m.profiles" $o $stage "$o/admit_profile01"
```

以上为运行记录，不要在排队或已启动时重发。queued 专用于等已有 order_consistency 的 21592 队列完成后发起一次 confirm01，轮询会检查远端作业进程、日志和显存。每次重试另建目录，先检查远端 PID、exitcode 与本地回执。若需在其他实验轮次复跑，先准备新根目录、相应约定和 cross01、token01，然后统一改用新根目录。check 用于校验无控制台。21592 上的正式训练使用 idle 检查空闲后发起，随后 watch、get、verify。后续只读实验用下方的修订流程。由交付者审阅每段结果后再启动下一段。confirm01 为准入 73 组零更新前向，smoke01 为两个损失各一次真实短批，fit01 正式更新，gate01 和 dev01 只做条件概率前向，original01 为原始 140 人自由生成。profiles 可用于 confirm、gate 或 dev。每段运行前核前段的实际散列与资格。上一步失败先查原因并另存，若阶段名改变需同步父路径。

每个组合含两名学生和两个更早旧题，一人各对一道。前缀固定一位学生和一个旧题，真实续写与相反续写各一次。两学生四格共 8 条序列。CE 的真值只来自公开记录。交互损失在同格从真假短语平均对数概率差计算，公式见 objective.py。预设指标为两种顺序、四个判断全部正确，另报未除长度的结果。重复学生对按当前题聚类。强制读出与原卡不带答案的自由生成分开，任何对照不能直接外推到教学质量。

## 2026-12-16 完成记录

原始拟用 21592，训练末段已保存后退出。不要重发已有作业。转到同一共享目录的 21647，用 recover hidden 回传原始结果至本地归档。具体哈希和外置权重位置见[中断核验](../../../outputs/pa_opsd/tutor_claims_20261216_r1/中断核验.md)。若迁移机器须同时保留 interrupted.json 指向的原包和权重。中断分支只认可本次已固定散列的随机末态。后续恢复、阈值、确认、开发和原卡均无更新。没有调用语义裁判的实现。

以下是实际北邮操作的顺序说明。复核现有成果使用下方本机命令，不要调用这些启动动作。transport 和 cpu_link 使用 hidden，配置 TUTOR_CLAIMS_PORT 为已验证的 21647。CPU 新短批 cpu_probe02 因首字差异退出 1。改对齐后 cpu_probe03 经 check、launch、watch、get 和 cpu_check 验收。21647 上所有 GPU 只读阶段依次为 confirm02、gate01、dev01、original01，均经 transport hidden 的 idle、watch、get 后以 verify 核验。confirm02 的 idle 还等待既有队列成功退出。aligned.py 运行前三项时按候选开始对齐，最后一项调用原始 infer。基座、旧训练和审计散列固定。跨机器复用需要核对实际端口、设备、作业状态、路径和前置凭据。新一轮不得沿用旧根目录。handover hidden 只检查和提醒，无关机或释放操作。

## 末态本机复核

使用顶部三个变量，在存有原始档案的 D:/OPSD 下运行。以下命令单独建立副本，不覆盖既有输出。正式 gate、dev 等结果采用对齐后的 gpu_calibration02。交互页面和复核脚本按本次归档读入已验收的输入。manual02 是 Codex 事后编码，support01 的索引限于已归档的训练日志。不要直接套到新模型。

```powershell
$check = "$o/review_copy"
New-Item -ItemType Directory -Path $check -ErrorAction Stop
python -X utf8 -m "$m.calibrate" $o confirm02 "$check/cal"
foreach ($stage in 'gate01','dev01') {
  python -X utf8 -m "$m.profiles" $o $stage "$check/$stage"
  python -X utf8 -m "$m.effects" $o "$check/$stage" "$check/$stage-effects"
  python -X utf8 -m "$m.baseline" $o $stage "$check/$stage-fixed"
  python -X utf8 -m "$m.baseline" $o $stage "$check/$stage-prior" gpu_calibration01
  python -X utf8 -m "$m.prefix_cost" $o $stage "$check/$stage-cost"
}
python -X utf8 -m "$m.original" $o original01 "$check/free"
python -X utf8 -m "$m.review_mentions" $o "$check/manual"
python -X utf8 -m "$m.diagnosis" $o "$check/diagnosis"
python -X utf8 -m "$m.conjoined" $o "$check/pairs"
python -X utf8 -m "$m.support" $o "$check/support"
python -X utf8 -m "$m.calibration_view" $o "$check/cross.html" dev01
python -X utf8 -m "$m.free_view" $o "$check/free.html"
python -X utf8 -m pytest -q tests/test_claims_align.py tests/test_claims_free_read.py tests/test_tutor_claims.py tests/test_tutor_repair.py tests/test_tutor_loop.py
```

先前 CPU 纯 BF16 的 cpu_full01 用旧版本 cpu_read.py，完整源码在 cpu_full01.tgz 中。新对齐版本用于短批确认，不把不同精度读数并表。统计脚本只比较本次固定 420/140 的原始样本、两序四格与诊断，另报完整中文回复。未做官方整段质量评分。
