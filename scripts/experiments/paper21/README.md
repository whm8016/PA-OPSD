# 论文方法对照与引用核查

**本轮新增请求已暂停。** [调用账本](../../../outputs/pa_opsd/paper21_20261220_r1/调用账本.md)记录 895 次新增请求和 52 人缺分。原额度没有追加，当前目录的 content/paused.json 阻止再次发起评分。下方历史命令记录了原入口。重做实验须使用独立目录。

## 本轮本地核对

统一以 `python -B -m scripts.experiments.paper21.start` 开头，后接下表参数。输入为本轮固定清单和结果目录，输出均在同一根目录按新标签创建。表中为已用标签，重放需更换目标标签。没有外部判分。

|参数|用途|
|---|---|
|`display preview01`|对原 B1 回答生成可查证的旧题预览。遇到缺图、多义、时间或来源不合格时不显示。原题与正误仅供独立面板使用|
|`evidence math06 sdpo`|为指定组准备去组名的 86 份纯文字题和全 140 人引用核查。另有 `evaluate 92,rewrite_control 93,critic`、`evaluate 94,scope 95,uniform` 等用 9 开头的纯本地入口|
|`claims history04 math04 first`|准备按人乱序的卡片与原文。盲读会话分别写 marks.jsonl 和 marks02.jsonl，先锁哈希再汇总|
|`comparison both03`、`reason reason01`|六个重点组取两次同人同类交集，另核示范与首错的官方理由。早期 both02 为四组中间版|
|`local offline02`、`report summary10`|复算本地数学错稿、请求用量、配对置信区间和历史评分。仅引用已核验的评测输出|
|`closing audit06`|对全部运行按样本、提示、教师、梯度、更新与请求账本复查。短批和正式的设备、原文件和哈希保留在每次运行目录|

反馈正式运行使用 sdpo_fit03、critic_fit03 以及 rewrite_control_fit04。通用重写原先的技术批与正式卡不一致，检查在发送前中止。换卡后用同卡 smoke04 通过才开 fit04。双路径两臂各自用同卡短批，要求触发正负两支并核验加权。相同起点的首批逐词核对，之后各组学生独立更新。校准只检查旧稿中已标出的一步，不能拿它估计整稿判别准确率。

[预设比较](../../../outputs/pa_opsd/paper21_20261220_r1/设计.md) · [运行目录](../../../outputs/pa_opsd/paper21_20261220_r1/) · [题号与数学错稿](../../../outputs/pa_opsd/paper21_20261220_r1/source02/题号与数学错误.md)

本文记录 2026 年 12 月 20 日的代码接口。实际完成情况以每路 verified.json、逐题原稿和本地审阅为准。工作目录 D:/OPSD，输入与官方脚本版本由 [原 B1 提交检查](../tutor_loss20/panel.py) 以及 [DK 训练面板](../dk_teacher128/README.md) 固定。每次启动用独立输出路径，本轮已用标签不能覆盖。以下是本轮命令示例。换实例需先核对身份、端口、GPU UUID、SSH 已登记主机指纹和接入回执。

```powershell
$env:TUTOR20_PORT="21592"
python -B -m scripts.experiments.paper21.start connect
python -B -m scripts.experiments.paper21.start run freeze jointdk_smoke01
python -B -m scripts.experiments.paper21.start run jointdk_fit01
python -B -m scripts.experiments.paper21.start score validate replay01
python -B -m scripts.experiments.paper21.start evaluate 02,jointdk
python -B -m scripts.experiments.paper21.start report summary01
```

启动器隐藏本地进程，记录时间、PID 和日志。connect 复用已有身份信息、无窗口 SSH/SCP 和共享目录，核对基座、教师、可用显存、队列和上传回读。run 在同卡技术短批通过后才接受同一版正式运行。queue 支持 `after=demo_fit01 sdpo_smoke01` 这种单设备串行依赖，前件须已启动。只含技术验证的短批无正式效果结论。连续实验结束后核对文件与队列，按接入规范提醒用户停止并释放。

## 如何归因

|方法名|学生的直接训练信号|最接近的对照|
|---|---|---|
|demo|只用 115 份新示范与 13 份原文回退，正文及结束符交叉熵|jointdk|
|jointdk|同一批示范 CE 与固定 420 SFT 教师正向 KL 各半。教师沿用 B1 原备课片段|demo 估计替换半个训练目标的价值。B1 估计换示范作用|
|sdpo|本批当前稿由固定快照核查。教师额外看校对意见，沿原稿对齐|B1 用相同参考和损失，无当稿反馈|
|critic / rewrite_control|学生先重写，再只对新后缀做蒸馏。原参考正文 CE 仍保留|同切点规则和生成预算，详细意见与通用提醒对比|
|oec / first / full|7B 初稿前文掩码。只学习专家接写、首个纠正动作、同一首错后的完整纠正后缀。未通过的行都学同一份 demo|first 对 full 控制前文和示范。oec 对 demo 检查换材料的效果|
|scope / uniform|同人 3 份当稿。判合格的组内做自生成 CE，判不合格的组内做反向 KL|同一分路，前者按困惑度加权，后者分支内等权|

- [GKD](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html) 和 [OPSD](https://proceedings.mlr.press/v306/zhao26be.html) 在本项目取学生当前前缀，固定同源教师额外看备课材料。DeepSeek 在示范及接写中提供文本，没有提供全词表监督。开发只用题目、学情卡、已预测的诊断和教学策略。没有独立的诊断、选题号、证据或动作分类损失。
- [SDPO](https://proceedings.mlr.press/v306/hubotter26a.html) 与 [CriticOPD](https://arxiv.org/abs/2610.20572) 采用[本地移植](../feedback21/README.md)。首批 4 人都未触发。保留这批失败回执，第二版 [review.py](review.py) 只审首处实质问题，要求引文唯一命中，由原稿分段位置重建切点，拒绝无锚点、超长和含新题号建议。核对位置不能验证意见的数学正确性。教师、校对者使用冻结 420 SFT，生成重写者是当前学生。批次按人平均。遇到无可监督后缀等情况退回 B1，保留每一人及失败原因。
- [OEC](https://proceedings.mlr.press/v306/lauffer26a.html) 与 [SCoRe](https://proceedings.mlr.press/v306/lyu26j.html) 的[现场记录和验收](../expert21/README.md)。接手来自冻结起点的一轮初稿，没有多轮中断和短程强化学习。首四条恰好全回退，因此技术短批从固定 128 人中选含真正接写的样本，正式运行恢复原顺序。按同题保留原学生词元，前文零 CE，后缀按有效位平均，再在 4 人内平均。首错组纠正动作后含结束符的所有词均屏蔽。回退沿用纯示范完整掩码。
- [SCOPE](https://aclanthology.org/2026.emnlp-main.1131/) 式 4–6 的改造。对每一份学生稿，给冻结模型同样的公开卡，用 A/B 与 B/A 两种排列，比较正负标签 logit 差的平均方向。属于教学代理标签，没有自动判题器的正确性保证。正分支用 softmax(学生平均负对数概率)，负分支用 softmax(教师平均对数概率)，温度与分支比例均为 1，权重不回传梯度。空分支不参与。对照除分支内权重外完全相同。直接算全词表反向 KL。实际训练费时和有效词元与单稿实验不同，主要比较这两组。
- [学情及经验](../education21/README.md) 在训练池固定 128 人上检验。只有已通过预设跨题门槛的提示可进后续继承。重编号评估 `start rename renamesmoke01 renamedev01` 对 B1 已训练权重作无更新、同一开发集 140 人配对。严格早于当前的卡内旧题号换成等长、该生 199 条历史未出现的编号，换号前后只允许数字词元不同。卡内题目、顺序、正误和当前题号不变。不能据此推断数学理解或实际学习收益。

## 输出和审核

### 实际追加和修订

1. 两轮技术批都未能仅靠模型审稿触发。第二版把“36 ÷ 9”改写成“36÷9”，且把去掉末尾零说成少十。第三版 [ground.py](ground.py) 优先使用学情卡和数学条件能直接核对的错误。查卡外引用、明说正误相反、减数漏零与被减数变十倍后把差也称为十倍。只在这些没有触发时使用第二版的唯一定位意见。图示不可见时排除自由审稿意见。实测干预必须区分环境与自评；前两版保留为未通过验收的技术批。
2. optional 为看到 101 和 4 的差异后追加的单变量检验。保留 127 人成功题号列表、历史、正文示范、备课摘录和损失，仅删除教师末尾“从中选与本题最相关的一题，准确说出两题共同的数学关系，”这一句。其余一人提示不变。没有在学生输入中新增禁用题号命令。该比较先做本机审阅，不能用来宣布官方评分改善。
3. 题号扩展检查见 [refs.py](refs.py)。数字出现在“第 1133 题”等自然语言中同样入列，排除“编号为 1 到 9”这种题内枚举。诊断、卡外、说反正误、无据过程和数学错各有不同口径。两次独立读稿的交集保留在 [配对核查](../../../outputs/pa_opsd/paper21_20261220_r1/both01/两次盲读.md)。

每个训练目录保存 payload、设备信息、传输包、启动命令、轮询、权重、实测梯度和部署生成。kl_gradient 与 ce_gradient 是逐位置直接梯度范数，屏蔽前文仍是后文条件。真实更新还查优化步数、学生权重移动、教师前后 logits 一致、教师无梯度、196 个投影以及重载复算。训练采样 192 个新词元，正文 CE 单独保留目标原长；开发贪心 192，批量 12。诊断单项离线复核不请求裁判。

`score validate` 只做原请求重放。只有 `score score` 或非 9 开头的 `evaluate` 数字批次会发语义评分请求。此任务追加 1,600 次上限，专家接写 128 次，教学最多 1,472 次，含最多 72 次重试。独立开发集 140 人逐人比较。原版 LongTutor ba40af3b9e976f5960c42a15a645c0e9c3a7d718 的 Content 子任务，北邮 deepseek-v4-flash，温度 0，2500 完成词元。相同人、同上游消息、同模型及参数并通过原解析复放方可复用。单一写进程维护全组账本，恢复时跳过已完成项。未通过时原样留在分母中，并列出最宽差值范围。未动封存集。

evidence 和 claims 提取原文，不替换模型给出的数字。math 与 history 目录按人生成盲稿、保存映射与锁定回执。数学只看 86 人可见题干，学情则看全 140 人。report 用逐人键和哈希核对映射。旧 B1 与新稿若盲读标准有差异，分开列原核查和复核。不得把规则触发次数、模型自判、盲读或评测裁判中的任何一个当成学生真实进步。
