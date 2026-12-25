# 原专家稿续训时，什么样的 OPD 能改善教学首答

2026-12-25　[实验目录](../../../outputs/pa_opsd/raw_opd128_20261225_r1/) · [本地核验](../../../outputs/pa_opsd/raw_opd128_20261225_r1/preflight02/verified.json) · [交接进度](../../../outputs/pa_opsd/raw_opd128_20261225_r1/handoff01/run.log)

## 先确定怎样判断收益

主比较 H 减 E，观察按教师不确定性混合 KL 相对项目正向 KL 的 Content 变化。R 减 E 检验改变方向，H 减 R 检验保留高熵位置的正向信号。H 与 R 的差还可能来自对两个方向的平均，缺少恒定混合对照，不能单独归因于熵门控。E 减 B 检验整套备课，E、R、H 各自与 A 和未续训 S 比较。B 与 A 同时改变 CE 系数和 KL。完整 140 人按 92 道当前题整簇重采样 20,000 次，种子 42。单种子开发集探索，未打开封存集。优先看四维等权平均，分列历史、策略、连贯、易懂和独立总体。对高分组复查错误历史、代答与数学错误。

|组|原专家正文 CE|教师输入|学生本人前缀上的散度|
|---|---:|---|---|
|S|无续训|无|[首轮起点](../../../outputs/pa_opsd/sft_foundation23_20261223_r1/README.md)，Content 2.8946|
|A|1|无|无|
|B|0.5|与学生相同|0.5 正向|
|E|0.5|数学、核验历史、教学要求|0.5 正向|
|R|0.5|同 E|0.5 反向|
|H|0.5|同 E|0.5 乘以按教师熵选择的散度|

S 保持 V4 完整卡 + 修订稿 SFT420 第一轮 8618589c，Qwen2.5-7B-Instruct a09a354，诊断和策略由原外置程序提供。按用户指示只改变本次各组续训 CE 来源，原稿第四轮结果不作起点。直接使用[原稿](../../../outputs/pa_opsd/raw_v4_420_20261223_r1/README.md)有已知无据断言、数学和代答风险，此次不改稿，不把原稿塞进教师备课，不据此改变冻结规范。教师复用[核验材料](../../../outputs/pa_opsd/v4_opsd128_20261224_r1/materials03/审阅.md)，有些引用与原稿不同，可能产生监督冲突。本轮比较在相同原稿下进行。另一个会话的修订稿 A–E 不充当本轮直接对照。

## 三篇 ICML 2026 正式论文的取舍

1. Zhao 等的 [Self-Distilled Reasoner](https://proceedings.mlr.press/v306/zhao26be.html) 让同源教师多看推理轨迹，在学生自己生成的前缀上监督下一词元。表 3 在 Qwen3-1.7B、AIME25、Avg@12 下，第 50 步正向、反向和 JSD 分别为 43.9、37.5、36.9，起点为 36.7。保留 E。项目用冻结快照和教育备课，部署单次贪心，不把数学多采样成绩当作教学收益。[正式 PDF](C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/LongTutor-论文补档/学生建模与OPSD/ICML2026_Self-Distilled_Reasoner_OPSD.pdf)
2. Jin 等的 [Entropy-Aware On-Policy Distillation](https://proceedings.mlr.press/v306/jin26e.html) 用 Qwen3-8B 指导 0.6B、1.7B、4B Base，在六个数学基准上比较多次采样。式 9、10 及算法 1 在裁剪的采样反向项上为教师熵大于 0.8 的位置加正向项，系数 1，教师 top-16 近似。H 借用阈值和方向选择。这里可见完整分布，为与 E 等权比较，按位置精确计算全词表散度，高熵位置取两方向平均，低熵只取反向。教师熵反映下一词的不确定性，不能保证事实正确。[正式 PDF](C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/Entropy-Aware-On-Policy-Distillation_ICML2026.pdf)
3. Shenfeld 等的 [Self-Distillation Enables Continual Learning](https://proceedings.mlr.press/v306/shenfeld26a.html) 用示范条件教师与在策略反向 KL 学习新技能、考察旧能力保持，包含 Qwen2.5-7B-Instruct，并讨论 EMA 教师。R 单独检验反向 KL，不引入 EMA、整份原稿提示或连续任务。三篇正式版本已在桌面核验，无缺件。[正式 PDF](C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/Self-Distillation%20Enables%20Continual%20Learning.pdf)

## 审阅回执和执行

Codex 核验 [封包](train.py)、[实际训练](train_learn.py)、[散度](divergence.py)、[逐例验收](lane.py)。固定名单取自 420 人训练池，128 人 57 道当前题，开发 140 人 92 题，无学生和当前题交叉。两部分公开卡合计 972 条历史，含 133 条官方前缀同刻记录，均未晚于当前题。涉及同刻记录时不推断真实时间间隔。开发只含公开消息、键和预测。最长上下文含 384 预算共 2,004 词元。训练原稿 22,012 个正文和 EOS 词元，最长 274。原始前缀时间和 V4 OOF 诊断沿用已冻结文件。

CE 对全部原稿正文及 EOS 直接监督。学生模型自主采样，学生使用公开消息，快照教师独立分词，二者拼接同一回复去尾序列，从各自提示长度减一开始对齐。冻结教师不给梯度。令 p 为教师，q 为学生，F = KL(p‖q)，R = KL(q‖p)，H 采用熵大于 0.8 时 (F+R)/2，否则 R。各分支先按人取有效位置均值，再对四人平均。无诊断金标 CE，无开头加权。反向项求固定前缀下对学生 logits 的精确梯度，不对采样操作求导。

[16 项梯度测试](../../../outputs/pa_opsd/raw_opd128_20261225_r1/preflight02/gradients.json)覆盖 FP32、BF16、17 和 152064 维、同分布、两种熵区域，另用 FP64 独立复算。真实短批每组 4 人更新一次并生成开发 4 人，核对位置、CE 及 KL 直接梯度、快照、LoRA 参数变化、重载和诊断单项离线复核。B 首批同分布允许 KL 为零。验收通过后独立从 S 加载，AdamW 5e-5、LoRA r8 α16、种子 42、每组 32 步。正式首步与短批核对。正式开发单人贪心上限 384，逐人记录自然结束、空答和截断。上游 ba40af3b9e976f5960c42a15a645c0e9c3a7d718 官方 Content 单项，北邮 deepseek-v4-flash，温度 0。新原稿实验合用一个账本，最多 700 个原始请求及 35 次重试，不另调 IC。

在 D:/OPSD 用下列命令启动。每次另建空根目录。交接程序只在前一任务两条训练队列完整验收后连接，校验原端口和设备身份、空闲、锁、基座及适配器。重新分配实例需更新接入信息。当前运行禁止重复启动。

```powershell
$env:PYTHONHASHSEED='0'
$root='outputs/pa_opsd/raw_opd128_20261225_r1'
function Start-RawOpdStage([string]$Stage,[string]$Module,[string]$Arguments) {
    New-Item -ItemType Directory -Path "$root/$Stage" -ErrorAction Stop | Out-Null
    Start-Process -WindowStyle Hidden -FilePath (Get-Command pythonw.exe).Source -ArgumentList "-B -X utf8 scripts/experiments/harness_forward140/silent.py $root/$Stage scripts.experiments.raw_opd128.$Module $Arguments"
}
Start-RawOpdStage preflight02 preflight ''
# 仅在 preflight02/exit.txt 为 0 后执行
Start-RawOpdStage handoff01 handoff 'preflight02'
```

preflight01 为初版，preflight02 增加实际步权重差及调度导入检查。handoff01 管理 access01、pin01、lane21592、lane21647 和 grade01。每组 short01、full01 对应的 _gpu/result 保存逐题原文、步骤与适配器，grade01_组名保存官方评分，report01 汇总配对表。运行状态查 launch.json、run.log、exit.txt、verified.json，待生成的文件不代表已完成。

### 本次回传中断与恢复

两路远端原作业均已完成。A_full01 和 R_full01 在回传时超时，未进入 grade01。access02 再次核对两卡身份，laneB02 接续尚未执行的 B。A_full02 和 R_full02 已把完整归档取到本机但 SCP 超时。A_full03 和 R_full03 复核远端包、任务退出码、原始输入、首步和所有原始输出，本地直接复用散列一致的包。目录中的 03 是回传编号。idle21647 和 idle21592 取相应恢复记录复核两次空闲。finish01 对 A、R 启用 grade02，继续用原账本的单写锁，合计上限不变。实际历史命令见各目录 launch.json，恢复后的入口为 recover.py、finish.py。仅在本次特定故障中使用。
