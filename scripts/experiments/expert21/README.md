# 7B 起稿，由 DeepSeek 纠正一个动作或接写余下首答

## 离线核对原词、接写位置和训练梯度

在仓库根目录运行 `python -B -X utf8 -m scripts.experiments.expert21.token_audit outputs/pa_opsd/correction_design_20261220_r1/replay04`，每次使用新目录。读取固定 fit、原稿、分段、专家回执、first 与 fallback 数据包以及 paper21 的 first、demo、jointdk 训练日志。写入 inputs.json、positions.jsonl 和 summary.json，异常写入 failed.log。按原始回答 token 从零起算，区间左闭右开，逐前缀解码到完整字符，另存直接梯度的起点。128 人均进入核对。该入口只复查既有记录。见[回放](../../../outputs/pa_opsd/correction_design_20261220_r1/replay03/summary.json)和[下一轮的监督设计](../../../outputs/pa_opsd/correction_design_20261220_r1/设计.md)。

入口与记录均以 D:/OPSD 为根。[归档](../../../outputs/pa_opsd/expert21_20261220_r1/) 只负责给训练提供数据。调用数据的训练入口由统一训练器提供。此目录自身不启动 GPU，不用正式课堂评分 API。

## 哪几种方法能比较

|文件|模型看见的前文|直接交叉熵监督|
|---|---|---|
|fallback.jsonl|原公开输入|[既有 DK 示范组](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/demo.jsonl) 原文至 EOS。含 115 篇示范和 13 篇原参考|
|oec.jsonl|公开输入和 7B 保留的原始词元前缀|经检查的专家接写全段及 EOS。无实质错误但接写有用的也可纳入|
|full.jsonl|同上|仅在引用可定位且复读确认首处有依据的问题上，监督全部接写及 EOS|
|first.jsonl|与 full 逐词相同|同一批确认过的错误，只监督首个纠正动作。后文和 EOS 贡献为 0|

未采用部分原样回退 fallback，保留题号及其原有损失供严格配对。learner 的输入 public 不包含审稿、题解、真实诊断、DK 的判断或接写理由。行内 teacher 仅保留联合训练原备课材料作为兼容字段。纯 CE 训练不应调用。训练须使用 gold 及 keep，禁止重编码 content。每人交叉熵按活跃位置数归一，再按人平均。第 k 枚回答词由第 len(prompt)+k−1 个输出位置预测，k 从 0 开始。掩码只消除直接监督，后续词依赖先前上下文，仍可能沿隐状态反传。

full 和 first 只改监督范围。oec 和 first 同时改变样本和监督范围。与 fallback 的差异还包含示范作者所见信息、文风变化、筛选和监督长度，不能单独归因于纠错。首答指标必须拿掉接管前文后，在全部 140 人上重新生成。不要将教师文字阅读当成模型更新或教学效果。

[OEC，ICML 2026](https://proceedings.mlr.press/v306/lauffer26a.html) 第 3.2 节保留学生开头，只训练专家动作，在软件任务中通过测试筛选。这次把一步对应到真实首答片段，按可见证据、首错及可用切点交接，由单次 AI 阅读复核。只留称呼的接写与真正保留实质正文的接写分开计数。复用起始模型一次生成的草稿，后续批次不在线重采样。

[Lyu 等的 SCoRe，ICML 2026](https://proceedings.mlr.press/v306/lyu26j.html) 第 4.2 节由教师修正首错后学生继续执行，必要时再干预，成功轨迹用于 SFT，另做短程强化学习。本次仅移植首个纠正动作，后续由 DK 书写。不声称完成原文的多次接管、学生复写、成功验证或强化学习。不要混淆 [ICML 原文](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lyu26j/lyu26j.pdf) 与另一本地同名 SCoRe.pdf。

## 教师输入

按[固定 128 人顺序](../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json)复用原始公开卡和初稿。逐人检查滚动前缀、来源、完整分词、严格早于当前时间的可引用记录和同题清除。聚合统计沿用原资料，没有独立重建计数；按 420 人池验证子集关系及开发学生、题号互斥。原 SFT 已接触该训练池，不代表未见样本泛化。开发只核 ID 和题号，不进入申请教师意见的内容。封存集未读取。

教师消息包括完整当前题、学情卡中的统计和可引用记录、预测诊断与策略、7B 初稿及可定位的上次审稿意见。意见作为待核实材料，不视为真值。内部参考题号帮助查记录，接写严禁新题号。只能在编号仍来自卡内的位置保留 7B 的前文。未直接监督的前文仍可能带有卡内号，原对照回退也可能包含卡外号。打印给学生的演示层和训练输入应分开处理，正式原文不得替换或删除编号后再评分。

## 入口与归档

以下记录 12 月 20 日的一次性命令。已有凭单和目录禁止覆盖。重跑需另建根目录及重新核实预算，不能重新执行已经发出的请求。生成与调用拆开。第一条检查后发其余请求。原并行入口按行检查独占凭单，后段在原入口访问前预留新预算并等 0 至 31 号收齐回执才继续。每人最多一次。新建调用不能复用已发送凭单，审阅只看最终正文和用量。

~~~powershell
python -B -X utf8 -c "from scripts.experiments.expert21 import *;prepare(ROOT/'plan01')"
python -B -X utf8 -m scripts.experiments.expert21.call probe probe01
python -B -X utf8 -m scripts.experiments.expert21.call rest rest01
python -B -X utf8 -m scripts.experiments.expert21.longer reserve 32
python -B -X utf8 -m scripts.experiments.expert21.longer launch runlong01
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_expert21.py
python -B -X utf8 -c "from scripts.experiments.expert21.pack import *;audit(ROOT/'audit01')"
python -B -X utf8 -c "from scripts.experiments.expert21.pack import *;pack(ROOT/'audit01',ROOT/'decisions.txt',ROOT/'pack01')"
~~~

[任务记录](../../../outputs/pa_opsd/expert21_20261220_r1/plan01/verified.json) 绑定来源及请求散列。calls01 存逐人申请、回复、错误和预算移交凭单。原日志 done rest 128 是已取得凭单数，含尾段预留，不能当成返回数。audit01 按全部回执计算真实用量。pack01 保留逐行决定、训练目标和汇总。decision 文件仅在机器校验通过后使用，由一次独立于 DK 的 Codex 逐条阅读填写。C 是首段纠错有据，O 是可用接写但错误位置或性质未充分确认，X 是不采用。缺图、截断、格式错、先前步骤无法确认、数学关系和史实冲突均须保留记录，不修订原回复。
