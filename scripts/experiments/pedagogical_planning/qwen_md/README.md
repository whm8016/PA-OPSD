# 直接训练 Qwen 选择证据、生成诊断与回答记忆问题

2026-12-19 · 第二路 · [预实验约定](../../../../outputs/pa_opsd/pedagogical_planning/qwen_md_20261219_r1/预实验约定.md) · [运行根目录](../../../../outputs/pa_opsd/pedagogical_planning/qwen_md_20261219_r1/)

## 两种训练输入

Qwen2.5-7B-Instruct a09a354 直接生成两个任务。一个任务先输出一项数学类比证据或保留意见，再输出英文诊断。另一个任务输出三个问答字符串。两个任务更新同一套 LoRA。证据选择是辅助任务。数学类比是否经核准、作答正误是否匹配、诊断单项离线复核、Memory 文本精确命中分别报告。未调用语义裁判，未做官方端到端评测。没有改动旧回复。

- 数据来自 gold_evidence_first/inputs_v1 固定划分，复用 transfer_scope_20261219_r1 的公开题面解析和题簇折，未读其预测作模型输入。第一路 handoff03/release 提供严格历史证据和静态题面条件。audit.py 从原始消息重新生成输入词元，逐人重放第一路证据。仅给模型局部事实。没有向远端发送验证标签、辅助分类器预测、参考解或教师表。
- 诊断先从本人严格早于当前题的其他题目中，取标签交集、字符二元组相似、最近作答各前六条的并集，每题保留最近一次，按时间排成本人的局部字母。raw 保留题面、时间、知识点、正误，state 追加历史各通道的正确次数、分母、批次数和每条记录的匹配线索。两个输入均无自动诊断或代答。两组共享同一候选召回过程，无法测出召回本身的独立效果。图像只有占位。
- 数学关系监督来自 transfer420_20261219_r1/build03/teacher_only。保留同构和变式的本人成绩，优先稳定成功、同构、近期。若只有答错或混合尝试，标注所选最近事件的实际正误。仅步骤、暂停和未核准记录不作为完整类比。没有核准可见项时监督“无”，其含义限于当前表和候选范围。首项是训练目标，复核允许列表内任一项。没有向学生提供金标选择或诊断作问题提示。监督训练时后续诊断读到金标证据前缀，部署用模型自己刚写出的证据。该差异要用同前缀教师实验继续检验。
- Memory 的提问对应已展示的作答记录，保留命中明示编号、共享标签和最近三条的并集，含当前题及记录中的同刻事件。问题固定打乱并重新排列答案，按原问号复核。此筛选可能漏掉与当前题不共享标签的记录，诊断任务不读取这段输入。缺记录、生成错误和格式无效均保留。问答不通过旧 Harness 改写。
- 训练侧 420 人内将旧题簇第 0 折的 95 人留出，325 人中抽 64 人。评估为留出 16 人与开发 16 人。较早的短批已看过题 1360，其中一例也在这次留出子集里。开发无同等级的数学关系金标，只查局部作答事实。跨人旧题复现详见 audit01。可用证据的判定覆盖受限，这些都是开发性检验。
- R 与 S 在同一裸基座、相同初始 LoRA、同一监督顺序上训练，分别接收 raw 和 state。推断对两个模型交叉使用两套输入。两组都从新表取得辅助监督，不能据此单独归因数学审核表本身。baseline.py 仅在本地读取历史 Harness 预测作同人对照。其可见历史和方法不同。

## 模型与损失

沿用 scripts/train_pa_opsd_sft.py 的 NF4、BF16、Q/K/V/O 注入和梯度检查点做法。r=8，alpha=16，dropout=0。初始无旧 LoRA。每条训练文本由提示和目标词元组成。输入截到最后一个目标词元之前，取末尾恰好与目标等长的 logits。第一个预测位置为提示末词元，目标末尾包括停止符。没有提示词元损失。每字段独立平均全词表 CE，再按证据 0.38、诊断 0.57、格式 0.05，记忆三个答案各 0.30、格式 0.10 加权。跨界词元归触及的值字段。按四条累积均值，AdamW 学习率 1e-4，权重衰减 0，梯度裁剪 1。种子 42。推断贪心，证据诊断 64、记忆 384 个新词元，超限和未结束单列。冻结基座通过权重文件 SHA、参数版本和 requires_grad 核对。此处无教师或跨代训练。

## 入口

本地从仓库根目录运行。tokenizers 使用本地基座的 tokenizer.json。远端复用北邮官方 OPSD 环境。job 的 ROOT 为本轮已冻结路径。另一次完整复现须先为 ROOT 指定新的运行目录，按实际实例更新 UUID 与已核准连接。所有执行目录只新建。历史运行的校验可以在现有根目录改用新的输出名。职能分离，prepare 只打包，job 通过现有静默通道按 GPU 锁启动，review 在本机按已回传原文计分。

~~~powershell
$m='scripts.experiments.pedagogical_planning.qwen_md'
$n='outputs/pa_opsd/pedagogical_planning/qwen_md_20261219_r1'
python -B -X utf8 -m "$m.prepare" "$n/data04"
python -B -X utf8 -m "$m.job" pack03 pilot state local
python -B -X utf8 -m "$m.job" pack04 pilot raw local
python -B -X utf8 -m "$m.paired" check01 pack03 pack04
python -B -X utf8 -m "$m.audit" audit01
python -B -X utf8 -m "$m.baseline" base01
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_pedagogical_planning_qwen_md.py
~~~

在隐藏的 Python 进程中运行 job，外部捕获 stdout 与 stderr 到每次独立日志。依次使用 short03 short state、state01 pilot state、raw01 pilot raw probe。probe 对同一 32 人附加更新前的无梯度生成，训练步骤、输入和学习率不变。每次等待回传，检查包内 SHA、更新与本地复核，再开始后续任务。禁止在新实例直接沿用旧 GPU UUID。短批的字段梯度是第一名学生各未乘系数的字段 CE 对可训练 LoRA 的范数，权重更新以实际累积后的差异为准。下列复核全程离线。

~~~powershell
python -B -X utf8 -m "$m.review" short03 review02
python -B -X utf8 -m "$m.review" state01 state_eval01
python -B -X utf8 -m "$m.review" raw01 raw_eval01
python -B -X utf8 -m "$m.paired" paired01 state01 raw01 state_eval01 raw_eval01
~~~



## 看到全拒选后补做的对照

主对照冻结后另加 gate。它与 state01 使用相同候选、状态、学生、选题目标、记忆任务和预算。第一行只生成有或无，第二行写旧题字母、关系、正误，或跳过，第三行写诊断。第一行和第二行的 CE 各为 0.19。诊断 0.57，格式 0.05。在同样的 64 条训练目标上，由一个决定的 33 次“无”与分散的 31 个具体字母改成 33 个“无”和 31 个“有”。同时变化了输出说明、前缀和分配权重，因此只能把差异归给整体调整。gshort01 取一个有核准项和一个无核准项的学生，分别测得直接梯度。主对照的 g 前缀以外短批仍用 5 和 134 两行的从零下标。候选位与来源行的下标见 local_only.jsonl。

GPU 入口从无窗口 Python 中启动。外层记录独立日志，SSH、SCP 使用现有的无窗口封装。先运行下列第一项并等回传完成，用 review 验证短批，再按相同方式启动第二项。每轮都需重新核实可用实例和 GPU 队列。

~~~python
import subprocess
import sys

def run_job(logfile, args):
    with open(logfile, "xb") as log:
        subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", "-m",
                        "scripts.experiments.pedagogical_planning.qwen_md.job", *args],
                       creationflags=subprocess.CREATE_NO_WINDOW, stdout=log,
                       stderr=subprocess.STDOUT, check=True)

# 依次使用 ["gshort01","short","state","gate"] 和 ["gate01","pilot","state","gate"]
~~~

~~~powershell
python -B -X utf8 -m "$m.review" gshort01 gshort_eval01
python -B -X utf8 -m "$m.review" gate01 gate_eval01
python -B -X utf8 -m "$m.report" report01
~~~

对每个生成序列保留词元、原文和结束标记。诊断以规定行的英文标签精确核对。证据须对上局部代码、复核关系类型和本次正误。诊断统计保留所有无效标签，混淆矩阵第五列即无效。没有核准项时“无”可以计为核准范围内的正确保留意见，有核准证据者另报恢复率。无审核的开发题只报引用是否符合本人的作答记录。Memory 采用三个非空字符串的严格 JSON 数组，失败计三问未中。只供离线诊断。
