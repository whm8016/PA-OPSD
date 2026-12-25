# LongTutor 训练池 128 人的 DeepSeek 对照

入口为本目录的 Python 模块。运行根目录为 [dk_teacher128_20261220_r1](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/)，相对路径以 D:/OPSD 为准。参见[研究问题和论文](../../../docs/LongTutor_DeepSeek强教师与反馈蒸馏方案_20261220.md)。

## 输入和边界

- 入口 build 读取 matched420 的清单和原有学情卡、grounded_opd 的教师备课材料、structure128 的 fit ID。校验 SFT 行、学习者和题号互斥、可引历史时间，删去可引用列表里的同题历史。保留上游聚合计数与预测诊断，不声称重新估计了它们。
- 固定 128 人 57 题。独立开发 140 人 92 题。正文生成只用 public。图题无图像张量。原始封存集未读。每个试跑只取开头一个技术批次。
- 远端 Qwen2.5-7B-Instruct 使用已有 matched420 的 sft420/adapter。校验当前设备 UUID、基座、冻结权重及打包文件。运行依赖项目保存的 code.zip，路径与哈希见 remote.py。不要在新设备直接沿用旧端口和 UUID。
- teacher 使用北邮 deepseek-v4-flash。示范只读公开输入。审稿另读本起点的零更新稿。截断示范回退原参考。审稿意见必须给出“修改”、可定位原文和非空改法，未通过就不加意见。该检查仅定位文字，不能证明数学正确。

## 本轮命令

以下为运行记录。新实验须先另建目录、确认当前 SSH 与本轮 API 授权。已完成的目录禁止覆盖。入口用无窗口进程，返回 PID 和日志，日志、请求凭单和失败信息在运行根目录。

~~~powershell
$m = 'scripts.experiments.dk_teacher128'
python -B -X utf8 -m $m build
python -B -X utf8 -m $m teacher demo
python -B -X utf8 -m $m teacher demo retry
python -B -X utf8 -m $m remote smoke_draft01:draft:smoke draft01:draft:run
python -B -X utf8 -m "$m.inputs" continue demo joint
python -B -X utf8 -m $m pipeline
python -B -X utf8 -m $m grade
~~~

pipeline 等待 draft01 校验，启动 teacher review，依次运行 continue、demo、joint 和 feedback。每组先 smoke 真更新、保存重加载、无特权生成、离线诊断，再从同一原始权重完整跑 32 步。每次返回后检查清单、模型哈希、梯度、训练与开发输入。失败保留现场，重跑用新标签。远端不含裁判凭据。

## 读结果

- plan.json 为预设，fit.jsonl 和 dev.jsonl 为样本，*_source.jsonl 记采用与回退。每组 result/steps.jsonl、rollouts.jsonl、responses.jsonl、adapter 和 audit.json 分别保留实际更新、逐人监督、开发集回复、权重和离线复核。
- CE 两组只监督正文和 EOS。joint 与 feedback 各取一半原 CE 和同前文正向 KL，学生现场采样，教师在同一学生前文另看备课信息。KL 最初八位权重 3，其余 1，按权重和归一。每组每人一次，四人平均后更新，AdamW 5e-5，裁剪 1，种子 42 加批次起始位置。
- 复用 LongTutor 固定提交 ba40af3b9e976f5960c42a15a645c0e9c3a7d718 的 Content 原函数，直接读取已有正文，原提示、解析及校验。每次请求和失败分开记在 content/calls。上限含重试 600 次，额外至多 40 次。四维均分与裁判独立 overall 分开。固定诊断单项离线复核不用 API。未跑端到端官方 JSON 任务。
- 本轮只研究第一份正文。自进化保留为从反馈提炼候选、留新题验证、有效才继承的下一环。本轮没有自动继承，也没有多轮学习效果证据。

## 回传与复核

教师本轮 256 个任务，示范补发 9 次，审稿交接补发 2 次，示范截断 13 条，审稿截断 11 条。旧稿审阅首 11 个请求上限 300，后续 1024。原始请求档案保留，不根据推理字段补写示范。命令中的 retry 仅读已登记的失败，不重发已收到的截断稿。

本次另运行过以下入口。finish 静默等待所有组验收后发起 idle 核验和弹窗，独立等评分完成后执行 compare 与 view。不要重复启动。GPU 释放由用户操作。历史核对、反馈分类和自进化候选均在本地，不修改训练输入。新建复核目录时用新的 final 名称。

~~~powershell
$m = 'scripts.experiments.dk_teacher128'
python -B -X utf8 -m $m teacher review retry
python -B -X utf8 -m $m finish
python -B -X utf8 -m "$m.evidence"
python -B -X utf8 -m "$m.tiecheck"
python -B -X utf8 -m "$m.rules"
python -B -X utf8 -m "$m.view"
$env:PYTHONHASHSEED='0'
python -B -X utf8 -m "$m.audit"
python -B -X utf8 -m pytest tests/test_dk_teacher128.py -q -p no:cacheprovider
~~~

[训练审阅](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/审阅.md) · [逐人示范与初稿](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/初稿、示范与审稿.html) · [结果](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/结果.md) · [开发集逐条](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/final01/开发集四组首答.html)。rules.py 的分类是本轮人工阅读后按本轮固定样本编号记录，不能直接迁移到新的样本顺序。

最终复核用 python -B -X utf8 -m scripts.experiments.dk_teacher128.praise 标记首句可疑表扬。审阅、评分完成后，report 模块由 final01 的数据生成结果表及报告主体，结论经人工式逐条复查补充。测试见 [tests02.txt](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/tests02.txt)。本轮 API 评分 560 份有效，另有 3 次长度到顶后重试，未超过授权。
