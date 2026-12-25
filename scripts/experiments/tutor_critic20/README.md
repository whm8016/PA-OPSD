# 数学反馈能否改变同稿的出错位置

[原方案](../../../outputs/pa_opsd/tutor_critic20_20261220_r1/方案.md) · [逐人输入校准](../../../outputs/pa_opsd/tutor_critic20_20261220_r1/panel01/) · [本机测试](../../../outputs/pa_opsd/tutor_critic20_20261220_r1/tests01/)

在 D:/OPSD 下用 Python、PyTorch、tokenizers 和 NumPy。只读取同一训练池内 128 人、57 题、53 个题干簇，来自 420 SFT 的首份贪心回答。先检查题干、位置和分词，再绑定已核验的同稿意见。原稿来自 dk_teacher128 的 draft01，数学审阅位置来自 tutor_harness20 的 observed02，反馈来自 tutor_feedback20 的 matched01。整个分支没有新的 API 调用。

|标签|同一 420 SFT 教师多看见什么|
|---|---|
|public、joint|公开原卡、旧联合备课|
|math、neutral|D 路已冻结的数学关系或等长中性句|
|dk、own|原联合加相同初稿上的旧 DK 或冻结 7B 意见。未通过结束和引文检查则不加|
|dk_hide、own_hide|只遮住引文字段，保留修改建议|
|clue、generic|先验知道哪一份稿有数学错误，加入原判理由或等长通用提示。两边均只对37处已知错稿触发|

### 命令

本机先执行如下两条。复跑使用未占用的新标签。panel01 只构建历史输入，7B 新意见在 prepare 时按实际回执另行加入。以下 batch 走已有隐藏窗口协调器、独占锁、设备及 SHA-256 验收，必须在已核实的当前实例上与同卡任务串行。脚本会先调本包 prepare，再做远端上传、执行、回传、verify。只有前四人真实短批核验通过才接受完整运行。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_critic20 local panel01
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_critic20.py
python -B -X utf8 -m scripts.experiments.tutor_loss20 batch v:pressure_smoke01:probe:smoke v:pressure01:probe:full
~~~

### 位置、损失和限制

- 既有标签为 73 对、37 错、7 缺图和 11 无判断。按原稿词元编号取完一个字，不从错误里重新挑模型容易修的。两个字符各跨两枚词元。真实前缀的最后一位预测下一个词，改动倒数第二枚生成词元只能改动最后一个要读出的分数。实际回答的后文不会作为模型前文输入。反馈已看过全稿，属于事后特权。
- 对同一前缀的全部词表，正向 KL 的分数梯度为学生概率减教师概率。反向 KL 的每项为学生概率乘以该词的对数概率比减去反向 KL 的差。JS 取平均分布，有 0.5 系数。entropy 使用本次 B7 的整词表反向项和固定教师熵超过 0.8 nat 时才加的前16词正向项。比较每个位置系数为 1 的负梯度。首批另在复制分数上用 PyTorch 自动求导逐项复算，不对模型反传。
- 若学生分布为 p，梯度为 g，小步移动 z → z − ηg 时，原词 k 的对数概率关于 η 在 0 处的变化率为 Σ pᵢgᵢ − gₖ。两个词元按已走过的前缀相加。这个量只描述各个词表分数可以独立改变时的一阶方向。训练时共享权重、同批次别的词和 CE 也参与更新。
- 所有分支的原始输入见 panel.jsonl，结果见 result/scores.jsonl。相同提示直接使用同一条记录。核验每条与先前 C 或 D 路归档的原稿 ID、提示和全部词对数概率或逐稿均值。明确理由和相同长度通用提醒是新增分支。rows.jsonl 是每个定位的变化，summary.json 分开报下降、上升和不变人数以及按题干簇重抽的配对区间。verified.json 检查四人短批复现、原稿哈希、零更新和模型不变。数学正确只指事先标好的局部。没有新增部署回答，不作整题纠错或学习效果主张。
