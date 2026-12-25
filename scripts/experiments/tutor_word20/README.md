# 同一旧题的完整正误陈述

[约定与追加等长对照](../../../outputs/pa_opsd/tutor_word20_20261220_r1/完整短句约定.md) · [首发在本机停止](../../../outputs/pa_opsd/tutor_word20_20261220_r1/word_smoke01/closed_local.json) · [短批准备](../../../outputs/pa_opsd/tutor_word20_20261220_r1/word_smoke02/prepared.json) · [两次输入相同](../../../outputs/pa_opsd/tutor_word20_20261220_r1/bindcheck01/verified.json) · [CPU 验收](../../../outputs/pa_opsd/tutor_word20_20261220_r1/tests01/)

从 D:/OPSD 运行。复用 tutor_transfer20 的公开输入、换标方法、已有适配器校验、逐词打分、右填充和更换未来词元的因果检查。初始权重来自 420 SFT。另两组为同一起点训练后的 B0 和 B1。没有额外备课、训练、裁判或经验更新。开放 140 人中预先确定的 85 人、64 个当前题号符合原卡和同题型交换条件。只比较两个旧题的结果，每人均给原始和交换后的公开语句。运行目录内记录完整输入、程序、发包、设备、逐题 logp、归档和回执。

|问法|答对时的结尾|答错时的结尾|分词长度|
|---|---|---|---|
|你之前答…|对了。|错了。|3、2|
|你之前的作答结果是…|正确的。|错误的。|2、3|
|你之前的作答记录为“…|正确”。|错误”。|2、2|

每个句子都整体分词后减去同一题号两个候选的共同前缀。对每个余下的词元，取其前一个位置输出的对数概率。各位相加就是条件联合对数概率，不用长度归一。分母为完整词表。只在两候选间比较时，完整给出两个候选概率之和。两句都不太可能时也保留。主口径是同一个人的两题在原卡和换标卡四句话都选对。人间等权，在 64 个题号上成簇抽取 20,000 次，种子 42。不用这个结果选择模型或补充官方评分。

```powershell
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_tutor_word20.py tests/test_tutor_odds20.py
python -B -X utf8 -m scripts.experiments.tutor_word20 prepare word_smoke02 probe smoke
python -B -X utf8 -m scripts.experiments.tutor_loss20 batch z:word_smoke02:probe:smoke z:word01:probe:full
```

批处理在发卡前依次绑定冻结输入、基座、权重、短批与执行环境。只在已核对的空闲端口使用。重复运行要换标签。远端执行 gpu.py，调用原 tutor_transfer20/gpu.py 中的 score、prepare 和 load_weights。短批按前四人和最重形状运行，正式必须通过短批绑定，前三份适配器逐题复核第一批。需要单独只读核验已回传的新任务时，用 python -B -X utf8 -m scripts.experiments.tutor_word20 verify 加任务标签。未得到 verified.json 的目录不进入结论。
