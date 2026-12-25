# LongTutor 的卡外旧题号 CE 对照

2026-12-20。研究问题是，训练稿要求学生模型逐位复述公开卡里看不到的旧题号，这种直接监督会不会增加部署时的卡外引证。先看卡外引用是否减少，再看卡内引用、从不引证、截断和误称正误是否同步变化。固定诊断来自原输入，更新只针对教学正文。

本轮的两次真实短批及两组 128 人训练已验收。见[跳过卡外数字](../../../outputs/pa_opsd/tutor_cemask20_20261220_r1/mask_fit01/verified.json)、[跳过普通词](../../../outputs/pa_opsd/tutor_cemask20_20261220_r1/placebo_fit01/verified.json)和[三组开发原稿复核](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/Placebo三组复核.md)。两组实际各有 275 个词元的整词表直接梯度为零，保留的 21,737 处梯度向量范数均为正。6 和 8 处目标单分量舍入为零，整向量仍有约 10⁻¹¹ 的范数，与解析结果相符。开发 140 人，卡外人数 3 和 7，第一处异题号为答对题 113 和 111 人。原组分别为 6 和 113 人。以下保留实验准备和预定检查。

## 与旧实验的区别

- [grounded_opd 的 route](../study_cards/grounded_opd/README.md) 屏蔽含不可核验成功引用的整句，CE 分母仍含全部位置，空出的权重转给在线 KL。
- [evidence_align](../../../outputs/pa_opsd/evidence_align_20261216_r1/结果.md) 修订正文，后续上下文和示范也随之变化。[number_cause](../study_cards/number_cause/README.md) 改当前题号单个数字作零更新探针。
- [12 月 19 日的 repair](../../../outputs/pa_opsd/adaptive_tutor/repair_1219_02/对照约定.md) 的 SFT 技术短批同时处理引用句和“非常棒”，从基座开始。
- 本轮从同一 SFT420 权重继续做固定教师 OPSD。mask 仅对旧题号数字的直接 CE 置零。原文、括号、其余数字、EOS、后续词元实际见到的前缀和训练教师消息都保留。学生仍可从后续 CE、在线 KL、共享参数或早先 SFT420 中学到这些内容。

## 数据与复算

[固定训练清单](../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json) 的 fit 为 420 人训练池内 128 人、57 道题。开发集 140 人、92 道题。训练池与开发集的学生、题号、去空白题干交集均为零。公开卡内 309 条历史均严格早于作答时点。无封存集、无 API。

[panel.py](panel.py) 用原 public 的“可引用历史”集合确定卡内题号，和当前题号分开。只处理方括号或中文方括号中全为阿拉伯数字的引用。重分词结果必须与原 CE gold 和 EOS 151645 逐位一致。先独立解码 gold 前缀和单个数字定位，再核对字符偏移。原 199 条历史只用于判断证据时间，不参与选取屏蔽位置。逐条对照 [refs01](../../../outputs/pa_opsd/tutor_harness20_20261220_r1/refs01/references.jsonl) 的样本、当前题、卡片、引用、正误、历史时间、字符与词元位置和 [历史 joint01](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/joint01/result/rollouts.jsonl) 的逐位置梯度范数。历史组只用于核查原数据。效果比较用开启确定性的新 B0 完整训练。

| 原稿内引用 | 人数 | 引用次数 | 数字词元 | mask |
|---|---:|---:|---:|---|
| 卡内有正确记录 | 51 | 53 | 202 | 保留 |
| 卡内其他 | 6 | 8 | 31 | 保留 |
| 卡外且有更早记录 | 31 | 37 | 142 | 屏蔽 |
| 卡外且只见于同秒记录 | 33 | 35 | 133 | 屏蔽 |
| 当前题 | 14 | 14 | 51 | 保留 |

31 和 33 人中有 2 人重叠。受影响 62 人，另有 66 人保持全部监督。卡外数字 275/22,012，占 1.2493%，保留 21,737 个 CE 目标，其中含 128 个 EOS。卡外引用未必虚构，37 次在严格更早的原始历史里有对应记录，另 35 次只在同一时刻出现，不能依此排序为过去经历。

历史 joint01 中，卡外数字位置的 CE 输出层梯度向量 L2 范数之和为 0.152199，异题号全部 508 位为 0.181640，全文为 8.370806。因此占异题数字的 83.79%，占全 CE 的 1.82%。这些是逐位置范数之和，不能替代共享参数梯度或实际更新比例。275 处均有在线同索引位置，零处与原稿拥有逐词完全相同的回答前缀。计算位置 j 时，要求在线序列长度大于 j 且此前 j 个回答词元完全相同。该检查不要求教师的备课消息和学生相同。

## 干预与归约

- **B0** 复用 [b0_smoke03](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/b0_smoke03/) 的确定性训练代码、fit/dev、gpu.py、learn.py 和 code.zip。对照实验只在新目录复制并修改 original.py 的局部调用。可审阅每组 original.diff 和 [objective.py](objective.py)。
- **mask** 对每个卡外异题引用的数字置零。按零基索引，首批第 1 人的 [2270] 对应 18–21，卡片中的 [2275] 保留。第 4 人的 [2403] 对应 16–19，卡片内 [2402]、[443] 均保留。第 2、3 人不变。
- **placebo** 每稿屏蔽与 mask 相同数量的近邻非数字单字代词、助词或标点。白名单见 panel.py 的 FILLERS。按最小化总绝对词元位移的有序动态规划匹配，并列取靠左的解。两臂屏蔽位置完全不重叠。距离中位数 8，均值 10.64，最大 61。该对照只控制同稿、数量和再归一化。功能词与标点也有信息，不能视为完全无关的词。历史 placebo 占全文梯度范数和的 1.31%，25 处在线前缀与 CE 相同，前八位置有 45 处，mask 的对应数为 1.82%、0 处、13 处。

每稿含 EOS 的原长度为 N，保留 K 个位置。CE 为 0.5 × 保留位置的交叉熵总和 / K。每稿在线 KL 为约 0.5 × KL(固定教师分布 ‖ 学生分布) 的加权平均，前 8 位权重 3，其后权重 1。原 B0 系数使用全 1 浮点向量归约，逐稿沿用原值，容许相对 0.5 最多 3×10⁻⁸ 的绝对舍入差。两部分相加，每 4 人等权平均，同步更新一步。无跨稿拼接后按总长度平均。受影响稿件原有保留位置的直接梯度按 N/K 放大，平均 1.02764 倍，最大 1.08333 倍。

学生只用公开消息。CE 的输入为公开消息加完整原稿去末词元，目标自最后一个提示词元的输出起算，位置 j 对应 len(prompt) − 1 + j。在线 KL 让学生和固定教师读取同一条当前学生采样前缀，教师另见原备课。诊断标签没有直接 CE 或 KL。学习率 5×10⁻⁵，AdamW，权重衰减 0，梯度裁剪 1，dropout 0，每步种子从 42 开始递增 4。采样温度 0.8、top-p 0.95、上限 192，部署时批量 12、贪心、上限 192。SFT420 父权重 SHA256 以 8dee48a365b1 开头，完整哈希和其他输入见各包 bind.json。

## 运行

从 D:/OPSD 启动。首次运行的标签已占用，复跑另选新标签。准备命令仅写本地包。GPU 由统一调度端执行，回传文件按同一入口的 verify 验收。

~~~powershell
$m = 'scripts.experiments.tutor_cemask20'
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_cemask20.py
python -B -X utf8 -m $m prepare mask_smoke01 fit smoke --arm mask
python -B -X utf8 -m $m prepare placebo_smoke01 fit smoke --arm placebo
python -B -X utf8 -m $m verify mask_smoke01
python -B -X utf8 -m $m verify placebo_smoke01
python -B -X utf8 -m $m prepare mask_fit01 fit full --arm mask
python -B -X utf8 -m $m prepare placebo_fit01 fit full --arm placebo
python -B -X utf8 -m $m verify mask_fit01
python -B -X utf8 -m $m verify placebo_fit01
python -B -X utf8 -m $m compare mask_fit01 b0_fit01
python -B -X utf8 -m $m compare placebo_fit01 b0_fit01
~~~

按调度端约定，在新建的远端 payload 中执行 python -B -u gpu.py `<model>` `<parent>`。父路径为已核验的 SFT420 适配器，设置 CUBLAS_WORKSPACE_CONFIG=:4096:8 和 PYTHONHASHSEED=0，沿用单线程 BLAS。每次任务本地根目录为 outputs/pa_opsd/tutor_cemask20_20261220_r1/`<tag>`/。

- 短批加载固定序列前 4 人，真实训练 1 步，公开读出前 4 人。两臂均保留 732/740 个 CE 位置，含 4 个 EOS。只作技术验收。
- 全量训练需同臂、同代码、同掩码的真实短批核验通过。训练及在线前向 128 人、32 步，公开开发读出 140 人。全量首批需与该臂短批逐题、逐步和逐位记录相同。
- prepare 产出 request.json、panel.json、evidence.jsonl、original.diff、prepared.json、payload/bind.json 和 payload/mask.jsonl 等。panel.json 描述全部 128 份历史 CE，prepared.json 标明本次实际计划训练人数。只传 payload，原始历史审计和评测金标留在本地。
- verify 读取 returned.json、return.tar 和 result 的原始轨迹、梯度、权重与回复。逐人输出 ce_audit.jsonl、dev_history.jsonl，最后写 verified.json。compare 在同题同人配对下给出 paired_b0_fit01.json，记录该标志两组各自出现人数、消失人数和新增人数，附同卡标记。
- 其余正文质量需另做同协议盲审和官方评分。卡外、缺乏先前记录、仅有同秒记录、从未出现、误称正误、只引成功、不引证、空输出及截断均按全部读出人数计算。同一人可以触发多个标志。离线四分类是固定预测的诊断单项离线复核，不能解释为续训改善，以上均不等同于官方 Content。

## 核验门槛和证据

1. 回传校验包、模型、归档和每个文件哈希。对齐所有训练稿、教师消息、原始词元和标签。首批须复现确定性 B0 采样、KL 损失与直接梯度，第 2、3 人逐条记录完全相同。更新后自然允许后续在线草稿改变。
2. 每个样本保留真实 CE 的每个位置目标分量、全词表梯度范数、解析期望、误差、原始逐词损失及同一组 logits 上假定保留所有位置的梯度。对保留位置，直接梯度为 0.125 × (softmax − onehot) / K，目标分量非正。屏蔽位置整个词表向量范数必须严格为零。解析值保留原数据类型的舍入，整体相对误差小于 0.012，逐位误差另外允许两倍 FP32 机器精度乘 0.125/K。后续步骤的假设全保留值只用于核查当步归约，不能代替另一个模型真实训练轨迹。
3. 原 B0 确定性内核首批另验 KL 解析梯度。每步记录 CE 和 KL 投到 LoRA 上的范数、夹角余弦、裁剪前联合梯度、学生参数变化及教师无梯度。训练前后校验固定快照，要求重载学生回复对应 logits 逐位相同。CPU 独立重算 392 个学生张量的变化及 196 个投影的有效权重变化。
4. [CPU 首轮](../../../outputs/pa_opsd/tutor_cemask20_20261220_r1/cpu01/run.log) 暴露近饱和目标的减法相消和玩具 KL 信号过小。改用 expm1、明确舍入界并提高玩具模型的可区分度后，[第二轮](../../../outputs/pa_opsd/tutor_cemask20_20261220_r1/cpu02/run.log) 和 [格式整理后的第三轮](../../../outputs/pa_opsd/tutor_cemask20_20261220_r1/cpu03/run.log) 均通过 12 项。含错移一位、错误卡片、目标篡改、错误归约、梯度翻转、真实代码的 CPU 微型因果模型更新和 B0 公共回复回放。[双包 128 人逐位回放](../../../outputs/pa_opsd/tutor_cemask20_20261220_r1/cpu04/report.json) 使用实际打包的目标函数入口，未运行 7B。
