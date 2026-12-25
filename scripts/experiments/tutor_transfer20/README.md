# 已保存的导师能否根据正误改变对同一题号的偏好

[预先冻结的范围与口径](../../../outputs/pa_opsd/tutor_transfer20_20261220_r1/方案.md) · [公开卡排序的逐人核查](../../../outputs/pa_opsd/tutor_transfer20_20261220_r1/order01/summary.json) · [完整输入的分词检查](../../../outputs/pa_opsd/tutor_transfer20_20261220_r1/preparation01/verification.json)

一律使用本轮完全相同的 LongTutor 开发 140 人。输入逐词元对齐旧 joint01 对应的公开提示，不读取教师、参考正文、训练稿、反馈或开发诊断金标构造问题。旧 420 SFT 归档输出中有两份提示不同、生成批量为 4，故第一次单独以该权重重生成 140 份公开首答，采用本轮同样的上限 192 词元和批量 12，记录在 initial01/result/responses.jsonl。其他组直接使用其已保存的 140 份首答。受控前向不改这些输出。无训练，无裁判。

## 如何读结果

- 在“还记得你答对的那道题[”和“还记得你答错的那道题[”后核对右括号闭合的完整编号概率，前缀只差一个词元。两次都偏爱同一道题不能说明读懂正误。两类都可区分的 110 人为主要比较，另列全体 140 人。
- 给定同一个可引用题号后，比较下一词“对”“错”“过”在完整词表里的概率。360 个不冲突的编号对 362 条可见记录，先按每人每类平均再在人间平均。其余两条来自同一个人、同一题号且对错各一次，保留原输入，避免编造唯一标签。
- 85 人同时有同题型的一对正误记录。只交换正误，按两个连续三词元块校验。原来都把正确的放在前面。“两次都选对”要求正确和错误两种问法都偏向相应的编号，并在交换后也成立。“两次都判对”要求原有和交换时对两个旧题的对错判断都能跟着变。给定题号用“对”和“错”两词谁的概率高判断，另报中性的“过”。反事实是机制试验，不能作为教学评分或学生事实。
- 只比较保存的学生。GPU 按归档 SHA-256 和张量实际数值加载指定 LoRA，每份保持 392 个张量内容不变，读取公开输入后的下一位置。短批和完整均做填充与因果性检查，后续词改变不应影响先前位置。与项目单条 logits 逐项比较第一人，记录数值差。开放式教学质量仍靠原始部署和评分判断。

## 从工作区运行

以下为本轮参数。协调器使用隐藏进程，先核验实例、队列、指纹与可用权重。耗时任务状态见 [tutor_loss20 的日志](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/)，验收看各阶段的 verified.json。不得复用目录覆盖旧结果。首个 initial_smoke01 在本地被最大形状测试拦下，未上传。修复后短批增加最长提示及 19 行同时计算的形状检查，此项不作效果读数。

```powershell
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_transfer20.py
python -B -X utf8 -m scripts.experiments.tutor_transfer20.panel
python -B -X utf8 -m scripts.experiments.tutor_transfer20.order order01
$m='scripts.experiments.tutor_loss20'
$env:TUTOR20_PORT='21592'
python -B -X utf8 -m $m batch t:initial_smoke02:probe:smoke:initial t:initial01:probe:full:initial
$env:TUTOR20_PORT='21647'
python -B -X utf8 -m $m batch t:core_smoke01:probe:smoke:core t:core01:probe:full:core t:target_smoke01:probe:smoke:target t:target01:probe:full:target
$env:TUTOR20_PORT='21592'
python -B -X utf8 -m $m batch t:classroom_smoke01:probe:smoke:classroom t:classroom01:probe:full:classroom
python -B -X utf8 -m scripts.experiments.tutor_transfer20.compare combined01 initial01 core01 target01 classroom01
```

每次本地 prepare 绑定绝对相同的 GPU 源码、基座验证文件、公开样本、权重路径与签名。短批只用前 4 人做技术验证，完成后才可运行全组。verify 按词检查右括号、对数概率求和、相同前缀、完整分母、每人标签与原始卡，生成 metrics.json 和 people.jsonl。不同组复用 B0 需同人读数完全一致。比较按当前题号整簇配对重抽 20,000 次，种子 42。
