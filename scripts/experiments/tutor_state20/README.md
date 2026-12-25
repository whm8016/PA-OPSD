# 用 LongTutor 旧作答检验学生状态特征

[结果与实例](../../../outputs/pa_opsd/tutor_state20_20261220_r1/结果.md) · [先验约定](../../../outputs/pa_opsd/tutor_state20_20261220_r1/预案.md) · [事后近期对照](../../../outputs/pa_opsd/tutor_state20_20261220_r1/近期对照约定.md)

在 D:/OPSD 工作区根目录运行，使用项目的 Python、NumPy、scikit-learn 和 tokenizers。无 API、无权重加载、无 GPU。只投影公开题干及同一学生的作答、时间和题目属性。原题目元数据使用已冻结的 student_state_research/20261218_r1/handoff03/release/items.jsonl，读取编号、知识点路径、图像标记和既有运算及求解目标。历史来源同 tutor_retrieval20，按本轮训练 128 人和开发 140 人固定名单，原始公开输入为 gold_evidence_first/inputs_v1 的 sft_memory_first 和 dev_prompts。未使用封存集。

### 运行顺序

先复算 268 张卡，再用 128 人选 k。每一步隐藏启动，等对应目录的 verified.json 后再执行下一条。示例是归档实用标签，再跑时使用新标签。复算入口同时绑定了原目录的佐证文件，原件保留。

~~~powershell
python -B -X utf8 -m scripts.experiments.tutor_loss20 card_audit rebuild01
python -B -X utf8 -m scripts.experiments.tutor_state20 start fit02 fit
python -B -X utf8 -m scripts.experiments.tutor_state20 start dev02 dev fit02
python -B -X utf8 -m scripts.experiments.tutor_loss20 recency fit recent_fit02
python -B -X utf8 -m scripts.experiments.tutor_loss20 recency dev recent_dev01 recent_fit02
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_tutor_state20.py
~~~

### 结果文件

根目录为 outputs/pa_opsd/tutor_state20_20261220_r1。前两轮逐次记录在 fit02 与 dev02，current.jsonl 核查辅导题与全历史的交集，history.jsonl 记录历史预测目标和当时可知的数字，people.jsonl 逐人保留网格误差，summary.json 汇总覆盖、分数、配对和区间。fit02 的 selected.json 先于 dev02 固定，后者加载并核对前者的签名。对照 recent_fit02、recent_dev01 用另一种算法逐目标复算，再加入全部历史按时间衰减。该入口同时核对归档旧版 fit01、dev01 的预测没有变化。新数据实验须另建版本和划分清单，不能当作本轮复现。

初算 fit01、dev01 仅保留排错，训练第 45 人同文同刻记录按集合成员计数时多标一条可见旧题。旧程序留在 occurrence01。recent_fit01 将毫秒截断，被核查拦下，未产生可用读数。后续使用微秒，运行日志在相邻的 tutor_loss20_20261220_r1 目录。tests02 七项检查含同刻、未来、重复、冲突、毫秒、空匹配和同一学生的重复稿。
