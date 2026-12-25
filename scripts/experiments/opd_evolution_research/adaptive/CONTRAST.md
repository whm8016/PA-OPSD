# 研究二　让模型从正反例中写出可检验的教学经验

适用范围为 LongTutor 固定 128 人的数学步骤。入口 [contrast.py](contrast.py) 负责经验提炼，[contrast_gate.py](contrast_gate.py) 复核回执并控制前向和评分。[首轮记录](../../../../outputs/pa_opsd/adaptive_tutor/contrast128_20261221_r5/结果与审阅.md) 停在跨题覆盖检查。此分支只产生供复验的候选，未接管模型继承。

## 谁提供了什么

- PPT 中 2.916 → 3.045 那次，[mine](../../tutor_loop/loop.py#L9) 从人工定义的三个程序中按修复数减两倍误伤数再减过滤错误数选一个。[教师输入](../../tutor_loop/task.py#L84) 另有过滤后的历史、允许题号和开头。原有 [adaptive](SELECTIVE.md) 已支持模型从失败记录提出候选和人工后备规则。
- 这里复用 [draft_source](../../education21/probe.py) 和带有局部正误、原文片段、判读理由的 [既有核查](../../../../outputs/pa_opsd/tutor_harness20_20261220_r1/observed02/labels.jsonl)。原稿来自 420 人正文 SFT 快照 8dee48a3…，与 PPT 父代不同。原始 7B 未自行判定数学正误，也未自行拟定规则。人工负责数据核查、问题定义、选择条件和安全检查，外部 deepseek-v4-flash 负责归纳和改写。
- 依照 [ReasoningBank，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/980ea04d23d1f6908964eba2a74afe45-Abstract-Conference.html) 的[成功与失败分支](https://github.com/google-research/reasoning-bank/blob/ed80611788292ea739f1effd31f16c53823b8a0d/WebArena/induce_memory.py#L146)，同时保留可取步骤与应纠正步骤。这里合并局部引文对比，不复现其完整智能体轨迹或测试时记忆。
- 借鉴 [GEPA，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html) 的[反思资料构造](https://github.com/gepa-ai/gepa/blob/a1c0d0339aaac1b547448c3b7f0aa7eab63ecc47/src/gepa/proposer/reflective_mutation/reflective_mutation.py#L476)和[提案模板](https://github.com/gepa-ai/gepa/blob/a1c0d0339aaac1b547448c3b7f0aa7eab63ecc47/src/gepa/strategies/instruction_proposal.py#L251)。给模型前版、评审意见和失败算例，预算内改写一次，重新复核。这里没有实现种群、Pareto 选择或多代合并。两仓库独立存于 external/self-evolution，未导入运行时。
- 正式论文集 PDF 已核对首页及页数。[ReasoningBank](<C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/ReasoningBank-ICLR2026.pdf>) 28 页，[GEPA](<C:/Users/USER/Desktop/论文/02-教育-RAG与Agent直接相关工作/GEPA-ICLR2026.pdf>) 87 页。预印本保留。两篇均已获取。

## 运行和判断

1. 从仓库根目录执行。检查固定 fit 是 420 人子集，核对原稿输入词元、回复解码、可引用历史的严格时间边界。按人、当前题、两种题簇及模板的传递重叠分四折。仅用其他折的原始片段和判读理由提炼。输入不含开发集、金标正文或姓名。每条引用可用 i 回查原记录，正例只表示局部一步成立。已撤销的第 97 号片段保留学生、不作错例。
2. 在来源题干中找三到六个汉字的连续词串。先搜索能同时满足三处错误和两处正例的五个互异来源，再按留折公开题干命中人数、词长、来源数排序，逐折最多一条。此处用到了目标题干的分布，禁止读取目标作答判定。评审后再对支持集做一次组合搜索。第二次单独请求只看规则及适用词，尝试构造数值反例。明确否定菱形底高法的可疑措辞另有人工编制的反例拦截。不同请求使用同一模型，不保证独立、正确或全面。
3. 同一候选命中至少三个目标题簇才有资格复验。所有候选都不够时，停止发包。P 只含原公开输入，E 追加动作和例外，C 追加等词元通用提醒。未触发时三组原样输入。GPU 不收来源引文、评分、规则评语、金标或密钥。技术批 4 人，仅验流程。正式筛选保留 128 人，三组均冻结同一 SFT，贪心上限 192。当前规则较窄，题干匹配不代表适用，图示缺失尤需人工检查。
4. [零更新入口](contrast_worker.py) 校验基座文件，复用 correction22 已固定哈希的生成脚本。远端在 payload 目录内执行 `python -B contrast_worker.py BASE PARENT`。连接、传输、短批和回传按项目接入指南进行，命令不会自行开机。整包带回 result 目录。使用 --smoke 指向含 payload 和 result 的已跑技术批目录才能生成 128 人包。--returned 指向正式回传目录，逐条核对消息、提示词元、模型、顺序和解码。评分另加 --score，按项目要求静默启动并累计调用数，新增上限 640 次。使用原 Content 四项均分，保留全部分母，风险同时对比 P、C。未触发输出漂移、空回复、缺分、未确认风险阻止推荐。
5. [value.estimate](value.py) 要求相对两个对照按人增益、逐簇删除后的最小增益都为正。全体、命中者及候选本折均需通过。replicate 只表示下一批复验资格。训练池已被 SFT 接触，交叉拟合仅隔离本次提炼。当前没有可用于新一轮训练的合格经验。禁止把这里的结果当作权重更新或教学质量提升。未来经独立复验后，才可在新的同预算实验中用原 adaptive 的固定教师和撤提示流程。

## 本机命令

```powershell
$module = 'scripts.experiments.opd_evolution_research.adaptive'
$src = 'outputs/pa_opsd/adaptive_tutor/contrast128_20261221_r5'
# 只回放已保存的九份请求，输出路径每次另取
python -X utf8 -m "$module.contrast_gate" $src "$src/audit02"
# 离线构造新材料。加 --live 才发提炼请求，每次新目录，最多十二次
python -X utf8 -m "$module.contrast" contrast128_local_01
Start-Process -WindowStyle Hidden -FilePath (Get-Command pythonw.exe).Source -ArgumentList "-X utf8 -m $module.contrast contrast128_new_01 --live"
python -m pytest -q tests/test_adaptive_contrast.py tests/test_adaptive_tutor.py tests/test_tutor_loop.py
```

保留 plan、public、sources、calls、fold、status 或 failed、usage。技术失败单列，禁止将空回执解释为拒绝经验。当前固定档案和模型核验可重放。使用新父代须重新产出原稿、核查和哈希，不能用旧标注冒充新一轮。
