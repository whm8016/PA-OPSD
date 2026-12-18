# LongTutor 题面备课对照

[实验预案](../../../../outputs/pa_opsd/plan_bridge_20261216_r1/预案.md) · [结果与判定](../../../../outputs/pa_opsd/plan_bridge_20261216_r1/结果.md) · [输入与评测审计](../../../../outputs/pa_opsd/plan_bridge_20261216_r1/审阅.md) · [逐人原稿](../../../../outputs/pa_opsd/plan_bridge_20261216_r1/逐人对照.html)

本入口只生成，优化步数为零。比较联合蒸馏和继续 SFT 在相同部署输入下的教学反馈。主要比较为第二阶段种子 314、有具体备课提示时的 Content 四项均分。固定教师训练入口见相邻 grounded_opd，权重来源见运行目录 cfg.json。实验目录为 outputs/pa_opsd/plan_bridge_20261216_r1。下述相对路径均从 D:/OPSD 起算。

## 输入与输出

- input.py 从 grounded_opd_bupt_20261215_r1/panel01/inputs/dev.jsonl 的 140 份公开输入中剥离题号行、时间和所有学情，只保留当前题正文和知识点。92 道题逐题去重，拒绝同号异文。基座禁用适配器后每题贪心生成一则提示。固定划分不变，开发参考只在本地核对和既有评分中使用。
- run.py 用 cfg.json 指定的已训练 LoRA 写作。原学情卡、外置诊断与教学策略保持不变，末尾加同一指令。blankjoint 和 blanksft 把具体提示换为“无”。各组保留完整词元和文本。原输入组复用旧运行，每组短批重放 4 条，核对旧输入与旧回复。新提示依然可能有错，手工数学核对表不在模型输入中。
- 回传目录下按组存 config.json、responses.jsonl、verified_remote.json、verified.json。根目录保留逐阶段日志、压缩包、退出码、传输记录和审批范围。诊断按四类本地计算，正文使用上游 Content 函数。评分已封账，复算不调用接口。

## 独立复跑

从归档目录复制 build.py、预案.md 和 verify.py到同级新目录。先核实北邮实例、公钥、依赖、空闲状态及先行队列，重新登记当前 SSH 端口与对应主机密钥。不要覆盖原始运行。build.py 在根目录运行，复用 grounded_order_20261216_r1/train.tgz 里的固定推理环境文件，产生带哈希的 train.tgz。远端工作目录为 ~/opsd-bupt/runs/ 下同名新目录，已核验的四份适配器和旧原稿在 cfg.json 指向的相邻目录。Windows 上使用 hidden.py push、hidden.py check、hidden.py run 顺序启动，watch.py 中的先行队列检查只对应本次资源，复跑前按实例现状核对。该队列不启动裁判。

归档 run.sh 调用 python -m scripts.experiments.study_cards.plan_bridge.run。顺序为 plan、joint314、sft314、blankjoint、blanksft、joint42、sft42。每组先执行 bash run.sh 组名 smoke，取回后在本地执行 python 运行目录/verify.py 组名_smoke，确认零更新、文本可读、4 人原样复现（plan 只查提示）才执行 bash run.sh 组名 formal。正式回传再次用 verify.py 检查每份提示、正文、外置诊断与分词。运行需开启 Python 断言。当前归档的种子 42 和空提示条件均无新语义评分。

以下为本地核对示例。统计输出参数必须使用未占用目录。数学复核原始文本、组别映射与冻结标签保存在 review_*，对新回复须另作隐藏条件的逐条审阅。interaction.py 和 view.py 读取归档中固定名称的结果，见审阅记录。

~~~powershell
$d = 'outputs/pa_opsd/plan_bridge_20261216_r1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pytest tests/test_plan_bridge.py -q
python "$d/stats.py" replay_scores scores
python "$d/stats.py" replay_math math old now note control extension
python "$d/stats.py" replay_facts facts
python "$d/interaction.py" replay_interaction
python "$d/change.py" replay_change
python "$d/consistency.py" replay_audit
node "$d/check_html.cjs"
~~~
