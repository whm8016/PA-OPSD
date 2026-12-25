# LongTutor 首份教学正文的本机复核

2026-12-20。在 D:/OPSD 的 Windows PowerShell 中运行。使用本机 Python、tokenizers、numpy、safetensors 和 pytest。无 SSH、无外部模型、无 API、无训练和 GPU。[逐稿约定](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/复核约定.md)和[同卡重跑补充](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/重跑和尺度补充.md)规定复核范围。这是离线证据排查，不能替代官方 Content。

## 输入、边界与命令

输出根为 [tutor_readout20_20261220_r1](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/)。每个阶段名只用一次。实际历史组 h0 为 dk_teacher128 的 joint01，首次 ref01 中曾用 b0 作为历史代号，已用 historical02 重新核验并更名。此后 b0 至 b5 专指确定性版本，须有相应 verified.json。所有新结果须在回传核验后运行，不得以旧卡历史组代替本轮对照。输出含逐题原文和本机文件路径，限工作区内使用。

第一批已归档为 [B0 同配方复核](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/B0同配方复核.md)。其流水线如下。下轮应沿用 labels_cal01,detlabels01，已标 170 份不同的题号与全文组合。已有目录名不可覆盖。

~~~powershell
$m='scripts.experiments.tutor_readout20'
python -B -X utf8 -m $m supervision detweights01 b0_smoke03 b0_fit01
python -B -X utf8 -m $m audit detdev01 full h0 b0
python -B -X utf8 -m $m deck detdeck01 detdev01 labels_cal01
python -B -X utf8 -m $m rate detlabels01 detdeck01 重跑第一批逐稿.tsv
python -B -X utf8 -m $m compare detpair01 detdev01 labels_cal01,detlabels01 b0-h0
python -B -X utf8 -m $m view detview01 detpair01
python -B -X utf8 -m $m replay detdrift01 detpair01 detweights01
python -B -X utf8 -m $m coverage detmarkers01 detweights01
~~~

replay 核对历史组与确定性重跑的逐人采样、逐位置梯度记录、196 个投影的有效权重差和部署变化。coverage 仅在已归档 B0 轨迹上预检 B5 的异题号标记范围。实际 B5 通过 audit 的 b5 组和 supervision 的 b5_smoke01 或 b5_fit01 读入。按采样原始数字词元解码位置独立核对 decision.jsonl，另列卡外数量。若 B0 或 B1 同时传入，则重算同一首批 B5 直接梯度相对基线的预期比例。首批或覆盖预检不能用作效果结论。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$m='scripts.experiments.tutor_readout20'
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_readout20.py
python -B -X utf8 -m $m audit smoke02 smoke b0smoke
python -B -X utf8 -m $m audit historical02 full h0
python -B -X utf8 -m $m deck historydeck02 historical02
python -B -X utf8 -m $m rate historylabels02 historydeck02 校准逐稿.tsv
python -B -X utf8 -m $m compare ref02 historical02 historylabels02
python -B -X utf8 -m $m view refview03 ref02
```

部署短批按同样公开输入读取最前 4 人，仅验路径。后续示例中的阶段须实际存在。非默认目录使用名为 b0=tutor_loss20_20261220_r1/b0_fit02 的参数，路径指向包含 payload、result 与 returned.json 的阶段。其他组用同样形式，须保留完全相同的公开输入和 ID，防止跨协议混用。

```powershell
python -B -X utf8 -m $m audit short03 smoke b0=tutor_loss20_20261220_r1/b0_smoke03
python -B -X utf8 -m $m supervision smokeweights01 b0_smoke02 b0_smoke03 b1_smoke02 b2_smoke01 b3_smoke01
python -B -X utf8 -m $m supervision weights01 b0_fit01 b1_fit01 b2_fit01 b3_fit01
python -B -X utf8 -m $m audit dev01 full b0 b1 b2 b3
python -B -X utf8 -m $m compare flags01 dev01 - b1-b0 b2-b1 b3-b1
python -B -X utf8 -m $m deck blind01 dev01 labels_cal01
python -B -X utf8 -m $m rate labels01 blind01 本轮逐稿.tsv
python -B -X utf8 -m $m compare final01 dev01 labels_cal01,labels01 b1-b0 b2-b1 b3-b1
python -B -X utf8 -m $m view page01 final01
```

- audit 先核原始开发输入、基座聊天模板、逐 token 公开提示、EOS 截止和解码，再对固定的 140 人补充证据。原始卡来自 joint01，199 条历史与公开当前题读自 LongTutor 固定版本开发文件。诊断金标只在本机读，固定上游分类另做「诊断单项离线复核」。summary.json 给出总体与四类明细。samples.jsonl 保留逐人原文、题号、证据时间和判据。review_history.jsonl 保留卡外、只错、明确矛盾、无引证与当前题号疑点。到达 192 和没有终止词元分开记录。
- supervision 从归档重新编码 128 条公开输入、教师输入及 CE+EOS。逐轨迹核对长度、掩码、归约、逐步梯度、公共首批及每臂 196 层有效 LoRA 改变。权重差通过双精度小矩阵分解独立复算。首批 B1 对 B0 的梯度重权预测及 B4 对 B3 的四倍预测在相应组均到齐时计算。该项没有重算完整 GPU 前向，教师冻结和生成过程需结合原回执。
- deck 输入为逗号分隔的 audit 目录和可选的旧 rate 目录。仅抽出 86 份纯文字题，在 63 道题内按题号和原文精确去重，隐藏模型和得分，用旧 witness.py 验算。不得以 54 份图占位题未判为无错。
- rate 须提供与 deck.jsonl 原文逐行绑定的人工或 AI 阅读 TSV，文件放输出根，首行为井号、空格和 deck 文件 SHA-256 摘要。后续每行四栏，由制表符分隔，依次为展示序号、两字符代码、原文摘录及判据。首字符 E 为明确错，D 为直接正确代答，U 为不定，P 为可行步骤。第二字符 c 为明示完整正确答案，f 为部分作答，w 为明确给错答案，n 为未明示。空稿按 Un 并写 <空>。逐一核验摘录、顺序、同文标注唯一性。
- compare 输入为 audit 及 rate 目录清单，缺少数学标注时以减号占位。输出 summary.json 和 paired.jsonl。每项按后组减前组，用同一 ID 配对，保留空稿和重复题，全体历史 140 人，数学 86 人，其余 54 人未评。区间按题号整簇重抽 20,000 次，另算题均和留一题敏感性。负差对明确错有利，正差对可推进有利。
- view 从已核验的 compare 阶段生成「错误证据逐人对照.html」。单击表格数字即可查看该组证据，切换学生、题号、关键词与指标时并排保留其他组。图片题只有题面占位。首次渲染因缺少 read 导入失败，现场保留在 calibration_view01，改后 [历史校准页](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/calibration_view02/错误证据逐人对照.html) 已通过。
- h0 的结果以 [reference01](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/reference01/) 和 [校准标签](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/labels_cal01/) 为准。startup01 记录未统一确定性的早期技术批，仅作实现核验。新组以实际运行回执为准，目录中的命令示例本身不表示结果。

## 口径限制

相邻题号是读过 B3 后新增的探索性检查，独立于已锁定的数学判定。运行 `python -B -X utf8 -m scripts.experiments.tutor_readout20 adjacent b3near01 b3dev01 b3-b1`。第一个参数为新目录，第二个为组名不重复的全量 audit 目录清单，后续为所有后组减前组的配对。已有目录不可覆盖。明确提到旧题号恰好等于当题号减一或加一时，先查原始 199 条事件。按卡内、卡外严格早期可查、只有同刻、全部未见依次划分。卡外不自动算错。opportunities.jsonl 给出 140 人两侧各一个编号的记录，即使全文未引也保留。citations.jsonl 保留每组每人及实际引用原句，changed.jsonl 汇出变动，summary.json 同时报人次与去重的人号组合。每人可引多个编号，分项人数不保证互斥。只核对编号证据，不能验证对旧题内容的复述是否相符。

卡外且严格过去缺失、同一时刻有记录、199 条都无记录分开。当前题号不当成异题旧题号，开头引用错题又夸奖只代表需要复核。做对和做错短语紧贴编号的规则偏保守。没有题号的旧题、对解法的猜测、说出的旧题数学细节及时间词均不能由题号命中单独证明。P/E/D/U 是单个 AI 审阅者的可追溯判断，不能据此断言实际学习收益。词元权重和散度的直接梯度只能在共同前缀、共同权重下作比例解释。跨步分布可自然分开。
