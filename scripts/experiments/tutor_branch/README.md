# LongTutor 同题学生的逐一损失干预

固定上一次 tutor_transfer 的 live3 起点、34 名受训候选人和每轮两个四人批次。训练池排查与原任务的开发集报告分开。入口使用 Python 模块，工作目录 D:/OPSD。下列命令描述已归档目录的生成顺序，不覆盖已有结果。复演应新建实验目录、对应修改 ship、retrieve 和 handover 的运行目录与实例校验，重新核对实例后再运行。远端需保留 tutor_transfer 的各代权重与固定环境。

```powershell
$b='outputs/pa_opsd/tutor_branch_20261216_r1'
$m='scripts.experiments.tutor_branch'
python -B -m "$m.source" "$b/source01"
# 复核 source01/blind.jsonl，归档为 核对.txt
python -B -m "$m.paths" "$b/paths01"
python -B -m "$m.spans" "$b/spans03"
python -B -m "$m.plan" "$b/probe01_in" probe
python -B -m "$m.reach" "$b/reach01"
python -B -m pytest -q tests/test_tutor_branch.py
python -B -m "$m.access" hidden "$b/access01"
python -B -m "$m.ship" hidden "$b/probe01" start
python -B -m "$m.audit" "$b/audit_probe02" probe01
python -B -m "$m.reach" "$b/reach02" probe
python -B -m "$m.plan" "$b/short01_in" short
python -B -m "$m.ship" hidden "$b/short01" start
python -B -m "$m.audit" "$b/audit_short01" short01
python -B -m "$m.retrieve" hidden "$b/weights01" short01 full omit149
python -B -m "$m.plan" "$b/drop01_in" drop
python -B -m "$m.ship" hidden "$b/drop01" start
python -B -m "$m.audit" "$b/audit_drop01" drop01
python -B -m "$m.retrieve" hidden "$b/weights02" drop01 full omit165 omit220 omit346 omit149 omit48 omit228 omit95 omit263
python -B -m "$m.impact" "$b/blind01" blind
# 复核 blind01/blind.jsonl，归档为 干预核对.txt
python -B -m "$m.impact" "$b/impact01" score
python -B -m "$m.handover" hidden $b notify
```

先复用相同学生、相同原文的旧标签。新增文本按学生分组，隐去组别与种子打乱顺序，逐篇记录编号、标签、理由。A 为无记录支持的归因，M 为数学或题意错误，AM 为两者，ok 为未见明确错误，unclear 为存疑。所有分母保留。补充口径见运行目录。固定诊断来自既有输入，实验不训练诊断。未调用官方 Content，也未使用封存集。

probe01 为零更新，short01 每臂 1 步，drop01 每臂 2 步，各自从同一 LoRA 权重和新 AdamW 起步。loss.py 是唯一损失入口。保留每位学生全部前向和四人分母，选择性取消单个损失。普通输入、贪心 192 词元、批量 16。达到上限单列。reach 的 visits 统计在自由生成的原始词元序列中精确复现了多少个训练条件前缀。spans03 只是对 13 个尚存错误的人工选段，不用于训练或改写输出。代码和配置哈希、逐批梯度、模型及生成见各运行子目录。结论与复核见[结果](../../../outputs/pa_opsd/tutor_branch_20261216_r1/结果.md)和[审阅](../../../outputs/pa_opsd/tutor_branch_20261216_r1/审阅.md)。

复核新增入口如下。先生成 impact01，保留原判断，再依次生成以下结果。线上正式阶段额外归档 generation_defaults.json。旧的前向和短批包保留当次 worker，不要求与正式包逐字一致。复算 penalty 时使用从当前运行目录只读查得的 interim01.log 及 penalty01.log。view01 的 Windows 换行校验失败，最终引用 view02。

```powershell
python -B -m "$m.fork" "$b/fork01"
python -B -m "$m.penalty" "$b/penalty01a"
python -B -m "$m.encoding" "$b/encoding01"
python -B -m "$m.persistence" "$b/persistence01"
python -B -m "$m.impact" "$b/impact02" recheck
python -B -m "$m.evidence" "$b/math01" review
# 参照补充口径逐稿复核总量标签
python -B -m "$m.evidence" "$b/math02" score
python -B -m "$m.view" "$b/view02"
python -B -m "$m.verify" "$b/verify02"
```

math01、math02 首次执行在复核整体标签前，核心题原文和数学结论未变。前向零更新的模型名为 parent，历史目录为 capture02，首次审阅用错键名的异常保留在 audit_probe01.err。
