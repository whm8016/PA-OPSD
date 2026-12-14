# 从历史作答到教学动作的三轮经验验证

2026 年 12 月 13 日。已在北邮 RTX 4090 D 实测。[运行记录](../../../outputs/pa_opsd/skill_evolution_20261213_r1/结果.md)和[审阅](../../../outputs/pa_opsd/skill_evolution_20261213_r1/审阅.md)包含方法、阶段与限制。该专项复用历史引导蒸馏的 Qwen2.5-7B-Instruct 适配器，未改变 V3、跨题选择器或 LongTutor 官方流程。

## 任务与边界

给定当前错题和时刻严格在先的六条记录，按最近同题作答决定先回忆、分步排查或避免声称做过。动作 A、B、C 只有一个 token。执行程序是本题的满分上界。评估对象是规则向模型的传递，未验证动作的教学最优性。六张卡包括实录抽取、交换正误、撤去题号、两种过时记录冲突与原卡倒序。只有原卡和倒序来自同一组真实记录。主指标是一人六次均答对。不同轮次的确认学生不可直接相减。知识点迁移仅用同一 XES 训练来源的其他学生，按末级名称相同判断，中文输出另计。

## 输入和产物

- 本地 XES3G5M 的 question_level/train_valid_sequences_quelevel.csv、metadata/questions.json，Gold 清单中的学生标识和开放部分的题号，bridge_opd_20261213_r3/panel。未加载封存题内容。
- 每个远端作业在独立目录中运行。run.py 复用同一共享区 bridge_opd_20261213_r3 的 scripts、pin 和 online/adapter，以及个人目录已验证的 a09a354 基座。按各批次输入包还原当时版本。原始 probe01 使用 data02，后续使用 data03。数据生成或重跑时需另选空目录，原实验结果不要覆盖。
- 每批 .launch.json 记录指令、时间、代码数据包 SHA-256 和目录，.verified.json 记录回传。所有训练留存 LoRA、输入 token、目标、逐步梯度和模型重载记录。知识点与动作评分保留逐人逐视图概率，中文回复保留原 token 和完整解码。批次内 manifest.sha256 为文件清单。
- transfer.py 是本轮专用的 Windows 前台传输脚本。重新部署时核对实例与分配截止时间，修改运行根、主机和端口。上传使用已登记公钥，不接管网页，不联网评分。

## 复算

在 D:/OPSD 下运行。优先使用已回传的输入及逐题记录。aggregate.py 先逐项核对公开输入 token、样本和标签，再按当前题或知识点聚类重抽样。

```powershell
$d = 'scripts/experiments/skill_evolution'
python "$d/audit.py"
python "$d/verify.py" probe01 probe02 smoke01 round01 round02 round03
python "$d/verify_practice.py" practice_smoke01 practice42 practice314 practice2718
python "$d/aggregate.py" locked.json
python "$d/summarize.py"
python "$d/clock_audit.py" score
python -m pytest tests/test_skill_evolution.py -q
```

构造新数据时，prepare.py 的位置参数指定新数据目录。transfer_data.py 的位置参数指定输出文件名，默认构造知识点迁移集，另加 `--clock --same-bank` 构造新学生时间交换集。先把脚本中的既有运行目录指向新实验。保留固定 Gold 划分并冻结输入哈希。

## GPU 实验入口

每一行对应独立工作目录，路径和完整参数见归档的同名批次 .launch.json。激活与历史引导实验一致的环境，并将父项目 bridge_opd_20261213_r3 加入 PYTHONPATH。下列顺序中，连续两轮的唯一连接是 state.json 指向的准许继承权重。

```bash
python -u run.py probe
python -u program.py
python -u learn.py smoke
python -u cycle.py 1 ../probe02 evolve sft static uniform raw
python -u cycle.py 2 ../round01 evolve sft static uniform raw
python -u cycle.py 3 ../round02 evolve sft static uniform raw
python -u challenge.py smoke
python -u practice.py 42
python -u score_check.py
python -u score.py base evolve1 evolve2 evolve3
python -u feedback.py check
python -u feedback.py base inherited fixed adaptive
python -u clock_test.py base evolve2 evolve3
```

practice.py 另用 314 和 2718，三种子只改变训练顺序及随机对照的取样。score.py 的完整 28 个读出与比较项见 locked.json。挑战练习是独立追加实验，固定程序硬目标 CE 和学生自选练习与主实验的分布蒸馏分别归因。两者都没有教学正文梯度或多 token 前缀在线采样。

## 追加诊断与等标签对照

复现时间交换时，先用 transfer_data.py 的 --clock --same-bank 选额外学生，再用 clock_test.py 读取 locked01 和 practice_eval01 的权重清单。调换时间本身不改变卡内位置。clock01 和 clock02 仅用于样本可用性盘点。新一批学生由 --fresh 选出，并排除上面三批和 external01 的学生。outcome.py check 为独立一步，train 为三种子等标签训练，eval 比较四组。第二次中文读出使用 feedback.py random fixed_again random_again。该阶段先后顺序、额外前向与探索性标记见归档。

```powershell
python "$d/verify_practice.py" outcome_smoke01 outcome01
python "$d/replicate.py" rep prose
```

实际归档还保留 Windows 传输记录。此脚本锁定当日截止时间，后续使用请按新实例重新设置。

## 选样与读出偏移的事后回放

2026-12-13。[研究假设、论文、指标与实验设计](../../../docs/自进化样本选择_文献调研与下一轮实验设计_20261213.md)。仅 CPU，Python 3.10+、NumPy，线性规划对照需 SciPy。请从 D:/OPSD 根目录运行，末尾指定未使用的新目录。

```powershell
python scripts/experiments/skill_evolution/selection_audit.py outputs/pa_opsd/selection_audit_local_01
python -m pytest -q tests/test_selection_margin.py tests/test_skill_evolution.py
```

输入锁定 outputs/pa_opsd/skill_evolution_20261213_r1 中的 data03/learn1–3、三个 practice 种子的 27 份训练轨迹、external01 与 fresh01 清单及对应 18 份动作预测。manifest.json 保存 SHA-256、样本顺序和网格。predictions.json 先 external 再 fresh，每人依次为原始和调分动作，0/1/2 对应 A/B/C。summary.json 保存逐模型结果、三种子均值、第二批按知识点聚类的区间、选择变化和旧候选并列。panels.json 只记录下一轮 144 人的两套候选 ID，按原始清单调用 selection_margin.panels 还原。priority 接收 [候选组, 视图, 三动作] 与对应标签，返回越大越优先的分数。新选样器尚未接入训练器。

首次复算 r1 保存阈值结果，r2 增加候选稽核，r2 日志截取为空，完整重跑 [r3](../../../outputs/pa_opsd/selection_audit_20261213_r3/) 的 summary.json 与 r2 文件哈希一致。无新增模型更新、API 或正式测评。

## 2026-12-13 晚　历史证据、教师错例与三动作学习

[结果、计分与归因](../../../outputs/pa_opsd/evolution_check_20261213_r2/结果.md) · [各批次和审阅](../../../outputs/pa_opsd/evolution_check_20261213_r2/审阅.md)。以下命令从仓库根运行，示例目录名仅供复跑，使用未占用的目录。输入为本机 XES 原日志和旧实验 data03、三轮软目标、LongTutor 公开前缀与已有回复、第一批和第二批异题预测、时间交换预测。读出实验按人保留全部错误。三动作只监督公开提示尾部的首字母，无中文或诊断损失。默认不下载模型。

~~~powershell
$d = "scripts/experiments/skill_evolution"
$o = "outputs/pa_opsd"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONPATH = (Get-Location).Path
python "$d/recheck.py" "$o/evolution_check_repeat01"
python "$d/abstention.py" "$o/evolution_risk_repeat01"
python "$d/reserve.py" "$o/evolution_pool_repeat01" --longitudinal --by-concept --metadata-history
python "$d/reserve_check.py" "$o/evolution_pool_repeat01"
python "$d/reader_probe.py" "$o/evolution_reader_small01" --smoke
python "$d/reader_probe.py" "$o/evolution_reader_repeat01"
python "$d/local_features.py" "$o/evolution_cpu_short01" --smoke
python "$d/local_head.py" "$o/evolution_cpu_short01" "$o/evolution_head_short01" --smoke
python "$d/local_features.py" "$o/evolution_cpu_full01"
python "$d/local_head.py" "$o/evolution_cpu_full01" "$o/evolution_head_repeat01"
python "$d/audit_head.py" "$o/evolution_head_repeat01"
python "$d/prepare_repair.py" "$o/evolution_7b_repeat01"
python -m pytest -q tests/test_skill_evolution.py tests/test_selection_margin.py tests/test_evolution_repair.py
~~~

local_features 仅抽取冻结 0.5B 特征，检查模型摘要、原词元及模型标准输出。local_head 的 --center 只扣首轮训练均值，--standalone 不加原字母分数。两项可独立使用，各自先在短批调用增加同样选项。每个正式目录有配置、逐人卡、轨迹、权重、分组统计、配对区间和状态。audit_head 从教师和学生快照独立重建每一步，输出 independent.json。reserve 的候选只做可用性验证，不自动开展确认评测。

北邮脚本尚待真机。只复用经核对的 bridge_opd_20261213_r3、基座和环境。新目录位于 $HOME/opsd-bupt/runs/<新实验名>/<阶段名>/，每次解包同一 bundle.tar，PYTHONPATH 指向共享区 runs/bridge_opd_20261213_r3。核对包内 SHA-256 及 parent 起点。运行 python -u repair_experiment.py probe 只做零更新前向与三例生成。复查后把该批 receipt.json 作为新目录 previous.json，运行 python -u repair_experiment.py smoke，每组只做一步真实更新，回传复核权重差和逐例输出后才将短批回执传给独立目录的 train 阶段。每阶段归档日志和 exitcode。六组均固定第一代、第二轮 48 人顺序与学习率；repair 仅纠正教师首选错误；Balanced 将缺失样本的相对权重设为 2.5。中文提示控制仅改变是否显式要求末级名称完全相同。保存首行严格匹配、格式失败、完整原文。verify.check 的 root 要指定为新回传根，短批目录以 smoke 开头。旧 transfer.py 的实例和截止时间不可复用。本轮未发起新的 GPU 或 API 作业。
