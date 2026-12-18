# LongTutor 长期历史、固定同源教师与两代小样本验证

2026-12-18　[研究复盘](../../../../docs/LongTutor_研究设计_20261218/复盘与后续验证.md) · [结果](../../../../outputs/pa_opsd/math_teacher_20261218_r1/结果.md) · [审阅](../../../../outputs/pa_opsd/math_teacher_20261218_r1/审阅.md) · [阶段索引](../../../../outputs/pa_opsd/math_teacher_20261218_r1/archive01/运行索引.md) · [上一阶段](../math_state/README.md)

已完成固定训练池的特征回放、零更新前向、同前缀分布核对、六人两代训练、去掉教师备课后的生成与本地读稿、可比样本盘点。实验用于检验正文学习机制。正式 PA-OPSD V3 仍经 [v3.py](../../action_distillation/v3.py) 或 [cycles.py](../../action_distillation/cycles.py) 使用固定教师。没有替换现有模型。

## 在本机复核

从 D:/OPSD 根目录使用 `python -B -X utf8 -m scripts.experiments.study_cards.math_teacher <模块> <新目录名> [依赖阶段或实参...]`。入口 [__main__.py](__main__.py) 在 `outputs/pa_opsd/math_teacher_20261218_r1` 下新建一次性目录，保留代码副本、参数、日志、状态与散列，拒绝覆盖已有目录。断言用于验证数据和实验条件，保持 Python 非优化模式。历史实参见索引，每次重跑给输出取新名并将下游输入名对应替换。

需要本机既有依赖目录 `.codex_tmp/diagnosis_probe_deps`、NumPy、SciPy、scikit-learn、tokenizers、safetensors、pytest、PyMuPDF、离线 Playwright Chromium 和 Qwen 分词器。另需固定训练数据、上轮 math_state 的 history01 等、tutor_lineage 的 live3、router_content_opd 的折外预测及本轮人工 TSV 和已回传文件。各输入版本由代码和阶段清单核对。部分阶段直接锁定来源目录名和哈希。以下命令为在现有归档旁新建复核输出的实例，均无远程作业和裁判调用。

```powershell
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher tests check_local01 math_teacher_1218
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher state_fit replay_test01 smoke
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher state_fit replay_all01 full replay_test01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher state_score replay_score01 replay_all01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher audit_steps weights_check01 verify_mech_gen1_02 verify_mech_gen2_01 memory01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher adjudicate reviewed01 deployment_read01 撤库读稿_复核.tsv
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher deployment_score read_score01 reviewed01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher conservation read_total01 read_score01 reviewed01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher readout_audit audit_local01 quote_panel02 reviewed01 read_score01 read_total01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher view local_page01 read_score01 read_total01 quote_panel02 quote_score01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher view_check local_page_check01 local_page01 read_score01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher capacity local_count01
python -B -X utf8 -m scripts.experiments.study_cards.math_teacher capacity_check local_pairs01 local_count01
```

## 历史路径与各项输出

| 目的 | 已采用的阶段或模块 | 判据与保留的证据 |
|---|---|---|
| 特征回放 | `state_fit feature_smoke02 smoke` → `state_fit feature_full01 full feature_smoke02` → `state_score feature_score01 feature_full01` | 8,851 条逐次预测，按人比较正误排序、按题比较人与人、等人对数损失。2,000 次按人或按题干簇重采样。 |
| 筛选教学输入 | prepare、refresh、quote → ship、verify → blind、deduplicate、adjudicate → score、quote_score | 先后两批 230，再做 580 稿。第三批用 quote_panel02、judge04。每条稿在普通输入和不同教师条件下比较，双顺序均保留。 |
| 同前缀差异 | probe、verify_probe、probe_score、sensitivity | 普通输入采样 58 条，用同一回复前缀计算教师 KL 和直接梯度。另作给定开头后的备选词元对比。 |
| 真实短批及一代 | `mechanism mech_short03 short` → verify_mechanism → `mechanism mech_gen1_02 g1 verify_mech_short03` → verify_mechanism | 核实 Qwen2.5-7B 与固定 live3，先验证一次更新和独立重放。两种子比较仅示范、固定起点稿、当前学生稿。早期 mech_gen1_01 验收失败，丢弃。 |
| 一条经验及二代 | `experience memory01 verify_mech_gen1_02` → `mechanism mech_gen2_01 g2 verify_mech_short03 verify_mech_gen1_02 memory01` → verify_mechanism、audit_steps | 从已验收一代训练错稿取经验。同父比较继续训练、等长提示和纠错提示。记录每步采样、CE、KL、直接梯度、权重差及教师不变。 |
| 无备课复测 | readout 的 test、first、second 各接 verify_readout。deployment_blind、deduplicate、adjudicate、deployment_score、conservation、readout_audit | 每模型同一 52 人，逐题原文、判定、同文与配对。采用 judge06、deployment_score01、conservation01、readout_audit02。已冻结的诊断按四类离线核对。 |
| 查阅与可行性 | view02、view_check02、capacity01、capacity_check01、tests06、delivery02、archive01 | 本地筛选器、全量学生对独立枚举、42 项回归、80 份论文与 13 张结果表逐格校对、已登记文件与代码散列。 |

## 运行边界

远程历史调用中，access、ship、probe、mechanism、readout 和 handoff 连接特定北邮实例。主机验证、GPU 标识、SSH 端口及适配器来源与当次任务绑定。未来用新实例需先核对接入信息、改本地绑定、检查静默 SSH/SCP，并按项目约定分别说明零更新前向、真短批和训练。复用正式训练结果先检查 `verify_.../verified.json` 和回传归档。阶段进程成功不代表方法通过。实例释放由用户在平台确认。

[support.py](support.py) 摘取已有 sample、loss_fn、logits、reference 和 change 函数，连同 SHA-256 留在每个训练包。正文 CE 只看示范回复，正向 KL 对齐相同采样前缀且只对学生反传。合格 16 个终点的实际步数、参数变动与标签来源见审阅。固定诊断及策略不作为独立训练目标。

本地六项是首个数学动作、整稿数学、学生事实、旧题是否有用、有无一步可做、完整且无代答。每条必须六项均过。判读来自本轮人工 TSV，先遮组、对齐被引用事实再回填全部分母。重复内容不删人。不能以此替代 LongTutor 官方语义评分或真人学习效果。正式评分另按项目固定版本、协议与授权执行。
