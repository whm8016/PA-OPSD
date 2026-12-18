# 从导师误引到中文辅导反馈的经验回流

[运行设计](../../../outputs/pa_opsd/tutor_loop_20261215_r1/设计.md) · [已冻结的轮次结果](../../../outputs/pa_opsd/tutor_loop_20261215_r1/cycles_review.json) · [数据审阅](../../../outputs/pa_opsd/tutor_loop_20261215_r1/data_audit.json)

## 如何定位一次更新

1. `prepare.py` 从 XES 训练日志提取当次错题和三条严格更早的作答。排除全部 Gold 学生，以及研究一起点训练及开发公共提示出现的题目和同规范题干。只读划分清单中的封存学生 ID，不读封存内容。每组独占一批学生和题干。仅将题干和知识点放入 GPU 题库。父代固定为 warm420 的 neutral420，基座与 LoRA 均核对哈希。
2. `task.py` 定义证据事实、中文回复请求和机械核验。真实卡含一个答对过的同知识点异题、一个答对过的其他知识点题和一个答错题。干预改动关键题的正误，另做等总数交换和倒序。这里“正确引用”指精确到知识点末级名称的异题成功记录。它是人为规定的教学任务，不是 LongTutor 对全部好回复的定义。
3. `loop.py` 从当前导师在来源池的成功和失败中选择证据过滤程序。候选为忽略正误、忽略知识点、二者都检查。用修复数减两倍损坏数再减程序错误数排序，针对新增误引、漏引或不提问添加提示。正反例 ID、选中程序和得分逐轮保存。程序得分只衡量可选证据，不代替真实回复验证。在独立准入池对比同模型获得提示和未获得提示时的回复。技能教师只保留筛过的记录，另给核查决定与开头建议。该组合同时改变可见记录和教学提示。硬编码的正确过滤器也可以执行这件事。
4. `train.py` 通过准入后独立复制父代学生和教师。学生读取完整卡片，按温度 0.8、top-p 0.95 在线采样。两边对各自提示拼接同一草稿去掉末词，取最后 L 个 logits 预测 L 个词。前向 KL 以教师为目标，前 8 位置权重 3，其余 1。每例先除权重和，再均分到四例。教师无梯度，学生只更新 QLoRA。对照包括相同公共输入和普通备课提示的 OPSD、直接学核查开头的 SFT。后者只学开头，无结束符。`matched.py` 为另加的硬标签对照，直接学同一技能教师贪心生成的前 24 个词元或更早的结束符，交叉熵按例均值。
5. `loop.py` 在轮换确认池关闭检索，同学习者正反两条取平均后做配对重采样，遵守[设计](../../../outputs/pa_opsd/tutor_loop_20261215_r1/设计.md)的三个风险限制。未通过技能准入就不生成新权重。通过准入却未通过确认则保留父代。三轮后才读统一留出与开发迁移。
6. `readout.py` 区分三种不同测量。统一留出测转移到新学生和题目的能力，另将相同格式任务移到 LongTutor 的真实卡片。原提示评测沿用 [研究一](../study_cards/plan_a/train.py) 的正文生成入口，批量 4、贪心、192 词元，不给技能。诊断为旧分类器预测。研究一沿用的分类前缀中有同秒记录，正文卡严格在先。不得把分类器得分归因给这次训练。
7. `review.py` 独立检查原始时间、分池、权重和日志。`metrics.py` 复算机械指标、置信区间和去检索保持率。`deployment.py` 对齐每条原提示词元并离线复核诊断。机械核验只检查开头、题号、文字模式与问号，不负责判定数学步骤。原版 Content 由授权范围内的独立评分入口处理。

## 复现

从项目根目录运行。北邮环境、SSH 指纹、端口和公钥须先核验。复现时替换新运行目录和当前端口。保留旧目录用于比对。每阶段 `start` 后 `status` 检查实际进程，退出后 `get` 校验 tar 的 SHA256 并回传。远端依赖同一共享目录内的 warm420 起点和已校验基座。

```powershell
$out = "outputs/pa_opsd/tutor_loop_20261215_r2"
python -X utf8 -m scripts.experiments.tutor_loop.prepare "$out/panel01"
python -X utf8 -m scripts.experiments.tutor_loop.prepare "$out/panel02"
python -X utf8 -m scripts.experiments.tutor_loop.review $out data
python -X utf8 -m pytest -q tests/test_tutor_loop.py
python -X utf8 -m scripts.experiments.tutor_loop.transport $out $port smoke02 start panel01
python -X utf8 -m scripts.experiments.tutor_loop.transport $out $port smoke02 status
python -X utf8 -m scripts.experiments.tutor_loop.transport $out $port smoke02 get
python -X utf8 -m scripts.experiments.tutor_loop.review $out smoke02
```

阶段顺序为 probe01 零更新、smoke02 真更新、cycle01 正式循环、read01 两组输出短批、read02 与 read03 开发生成、read04 统一留出，以及 demo01 和 demo02 补充监督对照。早期 probe01 与 smoke01 的旧版教师仅能从对应 tgz 原包复现。正式循环结束后执行 `review $out cycle01`、`metrics $out cycle`。按顺序执行 `deployment $out read01 skill sft`、`deployment $out read02 skill` 与 `deployment $out read03 sft`。留出结束后执行 `metrics $out all`。使用以上模块名时加前缀 `python -X utf8 -m scripts.experiments.tutor_loop.`。运行目录内的 grade.py 为获授权阶段使用的原版 Content 接入和计数，paired.py 以 140 人为分母、按当前题目分组配对重采样。新运行须另行确认语义评分范围。

## 桌面论文与改动

[CoEvolve（ACL 2026）](https://aclanthology.org/2026.acl-long.1055/) 根据当前轨迹中的弱项调整训练任务。本实验把错误分到误引、漏引和提问不足三类，生成条件化的备课提示。训练样本池事先冻结，没有复现原文的任务合成方法。[ScaffoldLM（ACL 2026）](https://aclanthology.org/2026.acl-long.325/) 将教学规划同学情记忆结合。这里把问题缩到一次可核对的回顾决策与下一步提问。[OPD-Evolver（预印本）](https://arxiv.org/abs/2606.17628) 提供快记忆和慢蒸馏的结构。本实验将规则入库与模型继承分开验证。[LongTutor（ACL 2026）](https://aclanthology.org/2026.acl-long.1371/) 用于开发集教学正文的迁移核验。
