# 导师判断列式时会被得数误导吗

2026-12-15 至 16 日。训练、短批、推理和本地统计使用同一份公开输入定义。[本次目录](../../../outputs/pa_opsd/tutor_frontier_20261215_r1/) · [主设计](../../../outputs/pa_opsd/tutor_frontier_20261215_r1/预注册.md) · [方法来源](../../../outputs/pa_opsd/tutor_frontier_20261215_r1/论文与创新边界.md)

## 能力和限制

给导师题干、当前一步要解决的小问题、学生写的一个式子。模型只判断运算能否表达该关系。参考答案里选的两个操作数固定，改变运算和右侧结果。精确算术另由 Fraction 核对。以 85 千米每小时、2 小时求路程为例，85×2=87 的运算对、计算错，85+2=170 的运算错、等式也错。不能由结果单独反推出错误在哪。真实学生没有给算式时须先问这一步怎么列式。

学生是 Qwen2.5-7B-Instruct 的 LoRA，父代来自 tutor_loop_20261215_r1/cycle01/result/r1_skill。父代曾用技能 OPSD 训练，此目录的优化全用原参考式的二分类标签。没有蒸馏损失，没有教师生成提示，没有按学生答案引入评测金标。题目、子目标及学生式子由 task.py 格式化。每批 16 个判断，包含 4 题，每题排序为对、对、错、错。令 z 为最后一个有效输入词元预测的下一词 logit(对)−logit(错)，y 取 +1 或 −1，损失为 softplus(−yz) 的批均值。训练没有给出正确下一词作为输入。另报全词表贪心首词，平分时二分类定为错。

## 运行前提

需要原工作区的数据、已核验的北邮基座和上轮 LoRA、上轮 warm420_bupt_20261215_r1/train.tgz 里的依赖以及原始开发卡。新建输出目录，勿覆盖本次结果。Windows PowerShell 先定义三个命令。把端口变量设为当前核验的实例端口，transport.py 固定项目既有主机及已核验主机密钥别名。不要在不匹配的主机执行。

```powershell
$Run = 'outputs/pa_opsd/tutor_frontier_20261216_r2'
function Invoke-TutorModule($Name) { python -X utf8 -m "scripts.experiments.tutor_frontier.$Name" $Run @args }
function Invoke-TutorStage($Name) { Invoke-TutorModule transport $Port $Name @args }
New-Item -ItemType Directory -Path $Run
Invoke-TutorModule prepare data01
Invoke-TutorModule transfer_panel eval01
Invoke-TutorModule retention_check prepare
Invoke-TutorModule bridge
Invoke-TutorModule audit panel
```

普通样本组的 ordinary01 是 eval01 面板加 data01/packet 下的 probe 和 round1 至 round3 文件。运行 `Invoke-TutorModule ordinary_panel ordinary01` 重建。保留 data01/keys.json、eval01_stepkey.json 与 bridge_keys.json 在本地。普通样本和大面板含评测输入，训练代码只读训练轮和准入文件。bridge.py 的中文目标与标注不打入运行包。

## GPU 入口

示例为 `Invoke-TutorStage probe01 start data01/packet`、`Invoke-TutorStage probe01 status` 和 `Invoke-TutorStage probe01 get`。每次只启动一项，先确认退出码为 0 再回传。get 检验远端包的 SHA-256，条件不满足不得继续。Windows 本机只运行前台命令，底层 SSH 与 SCP 无窗口。每阶段生成 in.tgz、run.log、pid、exitcode、result，配置和实际哈希在 result/config.json、binding.json。短批 eval01 回传名为 eval01_short。

| 阶段，N 依次取 42、314、2718 | 输入 | 入口与目的 |
|---|---|---|
| probe01，smoke01 | data01/packet | run.py 前向，training.py 真实一步；先做 audit smoke01 |
| cycleN | data01/packet | cycles.py，固定、动态、分层随机三臂，三轮。history.json 保存通过与回滚、候选和继承路径 |
| openN | data01/packet | ungated.py，保证三轮全部更新。相同前缀按父代哈希复用，否则重新训练 |
| eval01，evalN | eval01 | readout.py，先短批再读取正式各组。起点只在 42 中显式跑，权重路径相同共用读出 |
| retain03，retain04 | cards02 | retention.py，先核对原模型最短 48 张卡，后跑有回滚各臂 140 张卡和另构的 24 道开发题 |
| plain01，plainN | ordinary01 | ordinary.py，先一步与短评测，再复用无回滚随机组的题序，将错误算术版本替为相邻的正确算术版本 |

## 本地复查

回传每一项后，执行 `Invoke-TutorModule audit cycle42 open42`，其余种子替换数字。普通样本对照另做 audit plain01 plain42 plain314 plain2718。retain03 和 retain04 各做 `Invoke-TutorModule retention_check retain03`、`Invoke-TutorModule bridge_check retain03`，正式组替换结尾编号。每次使用从未写过的新统计目录，取全量分母。

```powershell
foreach ($Seed in 42,314,2718) { Invoke-TutorModule score scores01 $Seed }
Invoke-TutorModule score scores01 all
Invoke-TutorModule paired scores01
foreach ($Seed in 42,314,2718) { Invoke-TutorModule ordinary_check scores01 $Seed }
Invoke-TutorModule ordinary_check scores01 all
Invoke-TutorModule viewer
python -X utf8 -m pytest -q tests/test_tutor_frontier.py tests/test_tutor_loop.py
```

每种子和权重保留判定、逐题分差 NPZ、混淆矩阵、每个分支通过数和全词表首词统计。aggregate.json 给分池与切片，paired.json 给按原题聚类的配对区间，ordinary.json 给普通样本消融。三池等权，各题四个版本全判对记一分。遮掉右端后四次只剩两个不同输入。MathTutorBench StepVerify 按第一步是否为首错另算，汇报全分母及去争议去重口径。中文开发题八次全判对，140 张卡只核对旧题与提问形式。均不等同于 LongTutor 官方四维或诊断分。全程不使用语义裁判。

本次额外审查可用 Invoke-TutorModule selection 复算选题，Invoke-TutorModule errors scores01 按起点判错总数比较排序，Invoke-TutorModule interactions scores01 计算得数可见性对训练差异的影响。最终校验 ledger.py 对本次历史 19 个阶段锁定，其中含早期 retain01 的 16 条排查。复现正式批量用 retain03、retain04。retain01 的原始入口保留在其同名 tgz。当前代码不调度自动释放。
