# 从联合 42 继续训练，换教学示范有用吗

[配置](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/plan.json)　[确定性计算补充](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/protocol02.json)　[评测约定](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/评测约定.md)

## 已完成的结果

[结果和案例](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/结果.md) · [首答和学情卡](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/final02/三组首答对照.html) · [审阅](../../../outputs/pa_opsd/dk_joint42_128_20261220_r1/审阅.md)。原模型 3.191，A 为 3.171，B 为 3.296。B 比原模型和 A 均高，区间均包含零。未替换基线，未启用封存集。

## 这轮改动

学生加载 grounded_opd_bupt_20261215_r1/uniform/adapter（3.191071）。教师加载 matched420_bupt_20261215_r1/sft420/adapter，始终冻结。两者共用同一份冻结 Qwen2.5-7B-Instruct 基座，LoRA 分开。学生只继承权重，重建 AdamW，学习率 5×10⁻⁵、批量 4、种子 42。固定 128 人各一轮 32 步。真实短批只用于检查，不继承。

- A 用原教学正文。B 有 115 份完整的北邮 DeepSeek V4 Flash 示范，另 13 份原稿。均复用 dk_teacher128_20261220_r1 的数据。教师备课中筛出的原稿片段不跟着 CE 目标换。训练公开输入沿用上轮 128 人的版本，训练第 43 人去掉此前同题历史条目。没有批评意见、外部 logits 或额外筛选。
- [GPU 入口](gpu.py)调取 [已固定的联合更新](../dk_teacher128/learn.py) 的 step。CE 对指定正文和停止符按人取均值。KL 在学生实时采样的同一前缀上按教师到学生的方向计算，前八个位置三倍、其余一倍，句内按权重和归一，两项各半，批内平均。采样最多 192 词元，温度 0.8，top_p 0.95。调用链和测试覆盖因果移位、梯度、重载和冻结。
- [确定性入口](deterministic.py) 保持上述入口和损失不变。启用确定性算法并记录第一步全部 392 个张量的指纹。[短批和正式验收](checks.py) 校验训练首批、学生和教师输入、直接梯度和每步更新，A、B 各两次短批要求权重和部署输出一致。早期 a01 出现独立进程参数梯度范数微差，只保留作技术检查，未进入评分。若发现新的不一致先查明原因和保存中间证据。
- 开发集复用 3.191 当时的 140 份公开输入与顺序，固定诊断和策略，批量 4，贪心最多 192，保留早先同题记录的两人。输入与原模型按词元逐条核对，另报去掉两人的敏感性分析。原始 LongTutor Content 函数复用，四项均分为主，overall 单列。计入失败和空文，按 92 个题号整簇重抽。不代表端到端诊断和多轮教学效果。

## 入口及留痕

在 D:/OPSD 根目录运行。脚本绑定已归档的本轮目录和来源指纹，以下记录调用次序。复跑请用独立目录、实测 GPU 与端口重新固定配置，核验指纹，保留旧目录。命令中 remote、replay、idle、grade 经隐藏进程启动，日志和进程号写入本次目录，检查完成回执再进入下一环节。仅使用北邮 21592。主训练和开发生成不调用 API。评分阶段优先复用能核验同一评分请求的结果，本轮最多新增 300 次含至多 20 次重试。

```powershell
$env:PYTHONHASHSEED='0'
python -B -X utf8 -m scripts.experiments.dk_joint42 prepare
python -B -X utf8 -m scripts.experiments.dk_joint42.history train
python -B -X utf8 -m scripts.experiments.dk_joint42.blind seal
python -B -X utf8 -m scripts.experiments.dk_joint42.past seal
python -B -X utf8 -m scripts.experiments.dk_joint42 remote smoke_a02:a:short smoke_a03:a:short smoke_b02:b:short smoke_b03:b:short det_gate a02:a:formal b02:b:formal finish
python -B -X utf8 -m scripts.experiments.dk_joint42 idle
python -B -X utf8 -m scripts.experiments.dk_joint42 grade dry
python -B -X utf8 -m scripts.experiments.dk_joint42 grade score
python -B -X utf8 -m scripts.experiments.dk_joint42.evolution train_mine01
python -B -X utf8 -m scripts.experiments.dk_joint42.delta
python -B -X utf8 -m scripts.experiments.dk_joint42.blind make
python -B -X utf8 -m scripts.experiments.dk_joint42.blind show 0 5
# 查看全部 86 条后将三份判断与证据写入 blind01/part*.txt，格式见 blind.audit
python -B -X utf8 -m scripts.experiments.dk_joint42.blind finish
python -B -X utf8 -m scripts.experiments.dk_joint42.past make
python -B -X utf8 -m scripts.experiments.dk_joint42.past show 1 5
# 查看全部 140 人，按独立盲序记录在 past01/part*.txt
python -B -X utf8 -m scripts.experiments.dk_joint42.past finish
python -B -X utf8 -m scripts.experiments.dk_joint42.history dev
python -B -X utf8 -m scripts.experiments.dk_joint42.state state01
python -B -X utf8 -m scripts.experiments.dk_joint42.analysis final02
python -B -X utf8 -m scripts.experiments.dk_joint42.audit final02
python -B -X utf8 -m scripts.experiments.dk_joint42.report final02
python -B -X utf8 -m scripts.experiments.dk_joint42.view final02
python -B -X utf8 -m scripts.experiments.dk_joint42.diagnostics final02
```

- 本轮最初两次短批和 a01 已由原版入口完成。协议补充后启动的进程先接续收取 a01，再跑四次确定性短批和计分的正式两组。以每次 *.start.json、实际 payload、返回包、verified.json 及 formal_pair.json 为准。旧运行的复核不可套到新实验上。idle 核实全部回传及队列，给等待的 C/D 任务交接，不操作网页。
- 逐题文件为 final02/responses.jsonl，分组与配对在 final02/paired.json。筛查明确题号时区分卡上、未展示的严格在先、同刻以及无记录。数学排查单列，并保留盲序和判断说明。train_mine01 仅复核训练现场稿，候选不进入本轮更新。
- 解除遮蔽前分别在 blind01 与 past01 下保存 judged_masked.json，记录 concealed 字段为 concealed.jsonl 的 SHA-256，parts 为各 part*.txt 文件名到 SHA-256 的映射。diagnostics 使用两组独立遮蔽的留痕，按人列出明确错、未决、代答及旧题正误，重叠和差异写入 final02/补充核对.md。分组和评分不因这些补充项改变。
- 测试命令为 `python -B -X utf8 -m pytest -q tests/test_dk_joint42.py tests/test_dk_joint42_scores.py tests/test_dk_joint42_extra.py tests/test_dk_teacher128.py`。使用本机已归档的样本和真实回执，传输层用模拟故障验证预算，不消费 API。

state 从原始历史重建公开卡，检查 199 条记录的先后、相关作答数、正确数、同题型统计、时间间隔和四个证据位置。结果在 state01。首次汇总和代码保存在 final01，补充学情展示后用 final02 离线重放同一份评分，未增加请求。重新运行时不要改写已有目录。
