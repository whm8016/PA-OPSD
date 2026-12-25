# LongTutor 420 条局部修订与复核

本地入口保留原稿、旧短稿、新稿与后台证据。输出位于 [minimal420_20261222_r1](../../../outputs/pa_opsd/minimal420_20261222_r1/)。本次没有训练、教师前向或新增首答。示范取自首次 SFT420 有序清单。所有训练候选均只含原四个字段，审核信息另存。禁止将 cases.jsonl、审查意见、题库解答或打分理由用作训练输入。

## 重建与检查

在 D:/OPSD 仓库根目录运行。读本次存档；使用从未出现的输出名。检查已有请求时，analyze 读取固定的 freeze03、card03 及原账本。历史评分不应用于改写后的候选。先对比逐行散列。

```powershell
$env:PYTHONHASHSEED='0'
python -B -X utf8 -m scripts.experiments.minimal420.freeze replayA
python -B -X utf8 -m scripts.experiments.minimal420.supplement replayB replayA
python -B -X utf8 -m scripts.experiments.minimal420.math_controls replayMath
python -B -X utf8 -m scripts.experiments.minimal420.analyze replayReport
python -B -X utf8 -m scripts.experiments.minimal420.view replayReport
python -B -X utf8 -m scripts.experiments.minimal420.browser replayReport
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_minimal420.py tests/test_clean420.py tests/test_instructional_correctness.py
```

## 固定步骤

1. 在 [原卡对照](../../../outputs/pa_opsd/history_alignment420_20261222_r1/README.md)与 [CPU 检索复算](../../../outputs/pa_opsd/history_retrieval420_20261222_r1/README.md)中先查学生、时间、题号、正误和可见性。原始记录顺序和严格更早两种口径分列。同刻不能证明先后。诊断沿用预测，不能把此处的时间限制延伸成对整个旧诊断器的承诺。核对 [题面风险](../../../outputs/pa_opsd/history_retrieval420_20261222_r1/risk01/README.md)。
2. 按 112 个题号复用核验过的分问、证明、原图摘要和代答边界。只用原稿作编辑起点。保留称呼、公式、段落和能复用的旧题联系。分清题面给出的信息、记录正误和推测过程。案例数字要检查是否正好等于任一所求。修改记录位于 edits，a 至 d 为分片，z01 至 z06 依次覆盖复核后的局部变更。文件每行按竖线分为行号、实际引用题号或短横线、正文。〈3〉原样复制原稿第三句，〈3-5〉包含首尾，〈3-〉直至末尾，↵ 换行。还原函数见 __init__.py。编辑要读原文，脚本复现已留档决定，不能自动判准新数据。
3. 三路 Codex 对非自己写的稿件逐条交叉检查。审查B、C、D及后续补充文件均保留。大于20%的篇幅变化单列，超过192的逐条查第一步。对照旧的盲审与人工核验分别计数。本次复核者能看到题面、证据、原稿与旧修订，不能称作独立人类双盲验证。
4. freeze 调用实际 train.tokens_for 和本地 Qwen 模板，验证同一公开消息、输出范围、结束符、还原及长度。原卡只改 content。空卡方案单独调用 supplement，对空卡且统计为零的样本用可明确识别的内角和、同符号方程题干检索。只在同人、严格更早、排除当前题号后考虑。按间隔升序和原始位置择一，按该匹配集合重算统计。另核 XES 原始毫秒记录及卡片中题意，才生成对应监督。现场入口 add_card 不读 Gold。BRIDGE 是人工式编辑结果，仅复现本次示范。未对其他题族证明泛化。筛选时点不明的引用永不回填。
5. 固定 fit 128 在两稿上的参考、样本和行顺序逐一对齐。score.py 复用 dk_teacher128.grade.execute，只将原始官方 Content 函数用于示范正文；这是训练示范诊断，非官方开发集完整评测。上游 ba40af3b9e976f5960c42a15a645c0e9c3a7d718。v1、v2 的 config.json 中 gold 是共享适配器载入的 140 人历史归档自检散列，真正用于 128 人的参考为各次 panel.jsonl 中来自 SFT420 的 gold，deck.bind 绑定每个请求，analyze 对原响应再次走官方校验。四维逐人均值与独立总体分分列。批量 IC 复用原量表，匿名混排，每批六道题互异、三组各两份，按题面、卡内非同号旧题、原稿和待判文本评分。共同上下文及原稿自比可能引入偏差。每个人只参加一个配对位置，题号聚类自助重采样 20000 次，种子42。失败保留，分数范围按缺失全取1或5计算。均分差只用共同有效者，样本不齐时同时报最坏界限。不可把评分差归因于单独某种清洗动作。
6. 分析入口拒绝用变化的版本替换已评分文本。仅对 128 人存档文字作示范对照；正式首答还需同版学生部署输入、固定140人和两份原版评测脚本。教师和学生损失、梯度与真实更新均须在另行训练中实测。审计材料不交给学生或教师。

## 请求控制

score.py 是已执行的计费入口，历史参数分别为 v1、v2、ic。复算无需启动该入口。仅在新任务已有授权且重新绑定版本时运行。三路使用同一个北邮模型 deepseek-v4-flash，https://myai.bupt.edu.cn/llm-gw/v1 ，SDK 自动重试关闭，Windows 静默启动。两组各至多136次，其中各至多8次重试，批量 IC 至多72次，合计至多344次。旧工作已有656次，合计上限1000。超时按已发计数，失败保留。不可根据分数决定重试。每次请求通过 .claim、.json、.score 或 .ok 和 .error 回查。服务端未返回用量的请求不推算费用。

仅当两个 Content 进程已经退出且局改请求登记数恰为 128 时，recover.py 才能从未用的 8 个重试名额中补查短稿仍缺失的样本，每份至多再发一次。独立目录 recovery 保存清单与请求。重放分析时把补查并回短稿，检查对应学生的参考、候选和请求散列，所有环节共用上述 344 次上限。复算报告无需再次调用裁判。在 browser 通过后执行 `python -B -X utf8 -m scripts.experiments.minimal420.report replayReport`。
