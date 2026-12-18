# LongTutor 个人历史、错因与旧题引用

日期为 2026-12-18。阅读顺序为[六页说明](../../../../docs/LongTutor_研究设计_20261218/个人状态与教学证据_20261218/LongTutor_个人历史如何用于辅导.md)、[逐项审阅](../../../../outputs/pa_opsd/step_state_20261218_r1/审阅.md)和[实际命令及状态](../../../../outputs/pa_opsd/step_state_20261218_r1/阶段索引.md)。原有的[讲解复核](讲解复核.md)是单独的工作，不纳入训练或评测。

## 这次检验的能力

* 预测一名学生在新题上的整题正误。先复现原 8,851 次初答，再扩大到训练、二阶段和开发的历史回放。对数损失先按人平均。要点是控制题难、整体表现、练习机会和批次总分后，加入本人答对的具体题还有多少收益。
* 对真实当前错题做四类诊断单项离线复核。公开历史和严格在先的异题分开，比较是否加入新的结构、机会和个人成败。固定 420 人训练、二阶段 140 人和开发 140 人。没有裁判，保留全部分母和未解析列。
* 候选旧题引用是一个补充的内部动作试验。三位分别决定新题主关系与两条历史用途。合格的旧题必须只见过一次、严格早于目标题，三题分属不同题簇。只在总量相加、两量求差与两种分配三个粗类别内检验。实际纳入 155 道，101 道训练侧，54 道留出侧。208 例中 202 例为历史回放，6 例为原来的当前错题。诊断与三位动作不得合并。
* 仅在公开范围操作。没有学习效果标签、步骤级学生轨迹和官方内容评分。未打开封存集。未调用语义裁判。保留失败目录及为单元测试人工生成的 mocked01，后者的模型输出不得用于研究结论。

## 入口和材料

从 D:/OPSD 调用 python -B -X utf8 -m scripts.experiments.study_cards.step_state 模块名 新目录名 参数。每个阶段都拒绝覆盖。先核对 outputs/pa_opsd/step_state_20261218_r1 下的约定、前置阶段、冻结文件与本机路径。上游 LongTutor 固定 ba40af3b9e976f5960c42a15a645c0e9c3a7d718。使用 math_state_20261218_r1 保留的固定划分、公开历史、基座摘要与原预测，不自动获取数据。依赖 Python、NumPy、SciPy、scikit-learn、tokenizers、safetensors，图表另需 Matplotlib 与 python-docx。

下列是独立的本机复核示例。执行前替换新目录名。其余真实参数与原阶段代码哈希见阶段索引和每个 config.json。已结束的 GPU 命令用于溯源，不能把历史端口或以前的资源确认当成新租期的授权。

```powershell
python -B -X utf8 -m scripts.experiments.study_cards.step_state tests fresh_tests
python -B -X utf8 -m scripts.experiments.study_cards.step_state training_ledger fresh_train verify_short01 eshort_ok01 lok01 verify_42_01 verify_314_01 verify_2026_01 echeck_42_01 echeck_314_01 echeck_2026_01 lcheck_42_01 lcheck_314_01 lcheck_2026_01
python -B -X utf8 -m scripts.experiments.study_cards.step_state read_tree fresh_verify ext01
python -B -X utf8 -m scripts.experiments.study_cards.step_state assess fresh_score action_ext01 single01 ext01
```

* inventory、replica、algebra 与 equations.tsv 从公开题文和历史生成时间边界、题目表和代回核验。只用整题正误。人工数学编码按频率与题面选题，未独立双人标注。
* stream 与 wide 按月、按人隔离，学习者同一秒全部题先预测再整体更新。budget 和 envelope 核对从总分能复原的列，对固定预测器按同标签成功数动态规划求概率界。clock_features、clock_fit、clock_parts 负责当前错题诊断。完整旧历史与首次作答是两个口径。
* panel、coach、tree_inputs 负责内部动作集合和提示。学生公开输入无同类答案、结构编号或教师提醒。针对动作任务的教师材料含关系、方程和同类判断，已经接近弱标。代码顺序为当前题 1/2/3 表示加总、差、分配，引用 0/1/2 表示不同类、同类做对、同类做错。
* 训练走 scripts/experiments/action_distillation/v3.py step-state，由 launch_train 或 launch_second 打包。固定同源教师，Qwen2.5-7B-Instruct，三种子实际入口见 train_policy.py 与 verify_train.py。一代 CE、固定稿、实时稿和纯蒸馏。二代普通续训、仅重放、教师前缀改正、空提醒、约束、纠错提醒及三个补充组都训练完成。第一代独立读出见 first_score01。二代留出复测、重排接入模型与组合压力测试暂停，准备好的输入不代表已有结果。
* 截止本次交付的 13 份基座或一代权重只用无特权消息，主读出为合法集合逐位贪心，两序均要三位全对。枚举 27 条路径、投影正误、联合顺序合并另列，不能当官方自由生成。实测摘要、各题和子组见 first_score01。训练部分的逐步日志和权重在各阶段 result/。W、O 等缩写只在各自脚本与约定内有效。
* 检索用同一题库和不同题簇的候选。retrieval、rerank、replicate_retrieval 和 read_budget 分别核对选题、误引、补查与额外读取。验收是按指定逻辑复原两个题号、顺序及其对错，不把编码位数当整套系统的存储或推理开销。
* 结果目录为 outputs/pa_opsd/step_state_20261218_r1。部分阶段由本地目录联接指向当前 Windows 用户的 LOCALAPPDATA/OPSD/outputs/pa_opsd。迁移时先按哈希清单验证实际文件。归档包含本地研究用逐题数据，请勿随代码公开。
