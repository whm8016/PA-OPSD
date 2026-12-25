# D 路，筛选教师提示对首答有何作用

入口 `python -B -X utf8 -m scripts.experiments.tutor_harness20`。输出位于 [D 路目录](../../../outputs/pa_opsd/tutor_harness20_20261220_r1/)。只在本机准备与核验，实例交给同一调度器。程序不发网络请求。下列阶段名重复时另取新名。

## 设计先锁定

问题是固定起点的自教师是否更愿意沿学生草稿写出可信题号，是否更会处理当前数学步骤，及其能否教给看原卡的学生。以 [structure128 的 fit](../../../outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json) 为准，固定 420 人训练池中的 128 人、57 个当前题号、53 个题干簇。128 人已用于训练 420 SFT。开发 140 人只做原卡无特权部署读出。无封存集。零更新前向不用开发回答或标签来挑训练提示。46 人的当前题有图像占位，模型无原图。

七种输入都保留题面、原聚合、预测诊断和策略。除 public，另六组保留联合教师原有的通用切入点、过滤后参考示范和引用约束，均来自原 [joint01](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/joint01/payload/)。

|名|送入冻结教师的历史和提示|单项问题|
|---|---|---|
|public|学生原卡，无教师备注|同权重学生的基准|
|joint|原联合教师全部内容|原有备课信息的整体影响|
|brief|旧题一律只保留编号、时间、作答结果|压缩题干、选项、知识点的净影响|
|select|在 brief 上恢复优先的一条答对旧题全文|相对 brief 看一条题干，相对 joint 看其余题干|
|other|恢复同一学生另一条靠后的答对旧题|两组保留条数相同，正文长度和位置可以不同|
|neutral|在 select 后追加通用任务与提醒|控制额外提示的长度|
|math|在 select 后追加本题所求与数学步骤|与 neutral 在整段分词后逐人等长|

选择只在学生实际可见的记录中进行。核对 128×199 条原始历史。309 条卡片记录逐条匹配原文、结果、题号和严格更早的时刻，无同题。原始数据有同刻 143 条、更早同题 1 条。上游聚合和预测原样保留，不能把整套输入称为严格历史。优先用 [transfer420](../../../outputs/pa_opsd/transfer420_20261219_r1/build03/teacher_only/) 核过的同构、变式、局部步骤，再看去掉宽泛标签后的知识点交集数、最近时间和题号。5 人同构、30 人变式、9 人局部、83 人靠排序回退，1 人没有成功记录。相同优先级中，标签接近不保证数学上有用。56 人确有两个可比较的候选，其余 72 人不人为制造差异。没有把他人的解答当成本人的经历。历史记录只给正误。

数学目标与步骤来自 [structure420](../../../outputs/pa_opsd/structure420_20261219_r1/release/teacher_only/) 的人工核对表，四道图题改用文字能说明的条件。无需外部老师。本次仅测教师使用已整理结构的能力。没有声称能给任意新题自动提取。每组保留已有备课示范，仍可能间接包含旧题细节。

## 两个检验分开报告

1. 在 [SFT420 的首次原稿](../../../outputs/pa_opsd/dk_teacher128_20261220_r1/draft01/result/draft.jsonl) 上用原始词元重放，全程零更新。找第一处完整 [数字]，从第一个数字起，逐位统计教师给仍能组成卡内答对题号的所有数字的概率，保留第一次走错的分叉，走错后停止。每稿先平均，排除结束括号。64 份首引卡内答对，28 份首引其它，35 份无编号，1 份无成功记录。后两类保留在 128 人中并将该项配对差记作零，另报真实能核的 92 人。主看 select 相对 joint，另看 select 相对 other 及真正换题的 56 人。题号未列为成功不等于编造，没有逐条判断学生措辞是否在表扬。与照抄参考答案的相似度分开。
2. [57 个数学判断](choices.psv) 用另给的半句分别核对下一词的正确与错误写法。每个候选一个词元，前缀逐词相同，末尾提示位置预测首词。主看 math 相对 neutral 的正确 logit 减错误 logit，并报选择翻转和完整词表上两词概率。每题内部按人平均，再按 57 个题号等权，以 53 个题干簇有放回重抽 5,000 次，种子 42。另报逐人均值、看图与纯文字的限制。受控半句由本次人工拟定，和步骤表有语义关系，未介入学生出稿或训练。该指标只能用于排查。

仅以同一权重和同一轨迹上的差别解释教师目标。先看两项直接证据，再决定优先训练 select 或 math。若语义正向证据不足，后续单臂只能作为机制排查。零更新保留全词表正向 KL、逐词分布差模长及前八位三倍或等权的两种均值。未反传。每人每种输入仅推一次，逐人相同的提示复用。总计 798 份不同输入，两种前缀共 1,596 次前向，另 3 次复算。技术短批前 4 人只验收运行路径。

## 命令和文件

```powershell
$m = 'scripts.experiments.tutor_harness20'
python -B -X utf8 -m unittest discover -s tests -p test_tutor_harness20.py -v
python -B -X utf8 -m $m prepare probe_smoke01 probe smoke
# 由主会话的调度器上传 payload、运行、按清单回传
python -B -X utf8 -m $m verify probe_smoke01
python -B -X utf8 -m $m prepare probe01 probe full
python -B -X utf8 -m $m verify probe01
python -B -X utf8 -m $m prepare math_smoke01 fit smoke --arm math
python -B -X utf8 -m $m verify math_smoke01
python -B -X utf8 -m $m prepare math_fit01 fit full --arm math
python -B -X utf8 -m $m verify math_fit01
```

远端由统一调度器在每个全新目录以 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`PYTHONHASHSEED=0` 执行 `python -B -u gpu.py <model> <parent>`。哈希绑定 `payload/bind.json`，本地清单 `plan.json`、`preflight.json`、`panel.jsonl`。回传目录 `result/`，前向输出 `scores.jsonl`，核验结果 `verified.json`、`paired.jsonl`，全量另有 `paired.json`。所有短批都单独从父代开始。每类正式运行先逐文件匹配同配置已通过的短批。

训练 `--arm` 可取 select、other、brief、neutral、math，默认 math。直接复制同轮通过的 [确定性 B0](../../../outputs/pa_opsd/tutor_loss20_20261220_r1/) 训练代码和开发数据，只换教师消息。Qwen2.5-7B-Instruct a09a354，NF4、BF16，420 SFT 同权双副本，冻结教师。每批 4 人无跨批累积，共 32 步，AdamW 学习率 0.00005，梯度裁剪 1，种子 42 加批次起始下标。每份正文示范和 EOS 做一半 CE，每步由当前学生重新采样最多 192 词元，另一半用教师到学生的全词表正向 KL，前八位乘 3 并按样本权重和归一。因果移位一位，不提供独立诊断、证据或动作监督。检查首批学生原采样、CE 梯度与 B0 一致，后续允许随更新分叉，验收每步学生有效权重与教师不变、重载一致，开发贪心批 12。报告 `supervision.jsonl`、`rollouts.jsonl`、`responses.jsonl`、`audit.json` 与 `citations.jsonl`，四类诊断只核固定预测。尚未核验的 GPU 阶段以各目录回执为准。正文 Content 未在本模块调用。

## 离线补查

[本地审阅](../../../outputs/pa_opsd/tutor_harness20_20261220_r1/本地审阅.md)说明完整分母、三个人的真实记录及真实原稿的局部数学判断。参考稿中的异题数字按原 CE 归档复核，每人同时给出卡内、卡外、严格在先、仅同刻、完全缺失。原预测存在第 97、124 人同时引用两类卡外题，按人不能直接加总两类人数。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_harness20.reference refs02
python -B -X utf8 -m scripts.experiments.tutor_harness20.observed freeze observed03
python -B -X utf8 -m scripts.experiments.tutor_harness20.observed score observed_read01 observed02 probe01
python -B -X utf8 -m unittest discover -s tests -p 'test_tutor_harness20*.py' -v
```

原始引用回执为 refs01。新执行只作复现，另选目录。实际探针的二次读数始终使用成绩返回前锁定的 observed02。第一个参数是新建结果目录，后两个参数对应原稿标签和完整前向。单词对数概率的符号方向只作局部解释。样本中两个除号拆成多个词元，按原始 ID 依次复原完整字符，使用条件概率之积。命令不会消耗额外推理预算。
