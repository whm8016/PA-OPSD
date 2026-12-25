# 420 人训练池的冻结教师对照

[实验目录](../../../../outputs/pa_opsd/teacher420_20261219_r1/)保存本次运行。[统计约定](../../../../outputs/pa_opsd/teacher420_20261219_r1/统计约定.md)写明五组、分母与解读边界。

## 单项比较

用第一阶段 [结构表](../../../../outputs/pa_opsd/structure420_20261219_r1/release/teacher_only/) 与原 router_content_opd_20261212_r2 的训练卡片。只读原始 sft_memory_first.jsonl 中的 420 人。先从纯文本、两种方法均有答对异题、同一当前题能选出两种不同成功经历的样本中由 Codex 定向选 16 对。分组和追问在 [focus.psv](focus.psv) 固定，相邻两行对应同一当前题。行号从 1 开始。对齐稳定键、当前题、原时间和正误。通过原 classifier_content.features 复原历史统计。每人的原诊断、策略、系统消息、通用切入点及输出要求固定。旧题均显示真实题干、时间、知识点与正误。只显示一条，原卡其余可引用历史不展示。

* A 在原卡中沿用 bridge_opd.view 的知识点交集数、时间、题号排序，B 用结构表通过的首条答对异题。排除有图、有警告或暂停使用的题。两种方案均统一明确应使用所选记录。对照只测选哪一条，无法估计从没有合适旧题变到有旧题的价值。
* M 在 B 上仅追加 pairs 的 shared 和 delta。所有组原有的通用数学提示均保留。提示变长是干预的一部分。这个比较没有重放早期整套 EPI-OPSD 提示，也不单测等长文字中数学含义的作用。
* P 在 M 上追加一个基于该生成功题与当前题差别的追问重点，X 把同题两人的追问互换。P 对 M 检验增加追问建议的总效应。P 对 X 保持整组追问文本分布一致，检验匹配的额外作用。比较的是由 Codex 预写的提醒，不是从失败中自动提炼规则的质量。两种追问数学上都应说得通。没有把别人作答当成本人证据。

## 运行与复核

在 D:/OPSD 根目录运行。示例用新的目录名。首版未满足引用约束，保留在 plan01 和 gpu01，禁止引用。修订后为 plan02、audit02.json、gpu02 与 content。已运行的目录不覆盖。新增批次先调整独立运行目录和当前实例信息，另取本次语义评分授权。已有运行可离线重放分析，不必重新评分。

~~~powershell
$m='scripts.experiments.study_cards.teacher420'
python -B -X utf8 -m "$m.panel" plan03
python -B -X utf8 -m "$m.audit" plan03 audit03
python -B -X utf8 -m "$m.launch" access access03 probe
python -B -X utf8 -m "$m.launch" access gpu03 run access03 plan03
python -B -X utf8 -m unittest discover -s tests -p test_teacher420.py -v
~~~

[panel.py](panel.py) 的 package 从项目源文件提取固定函数，快照保存在 payload/original.py。沿用原 verified_base、new_student、ids 和 generate。Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28，NF4、双重量化、BF16、SDPA、LoRA 禁用。所有参数冻结，逐组检查版本计数和梯度，零优化步。种子 42，按固定顺序打散，贪心，批量 4，上限 192 个新 token，原文不裁切。批内左填充长度可有差别。同一输入复用一次。先运行第 45 和 154 行的 9 个输入，检查可解码，再跑其余 145 条。核对归档哈希、每个输入的分词和输出逐字解码。按固定预测离线复核诊断，用四类原标注计算混淆矩阵、各类召回和 Macro-F1，空输出和全部分母均保留。无训练损失、学生更新及无特权部署实测。

[launch.py](launch.py) 使用无窗口进程启动 access 和 grade。access 沿用当前已登记的北邮主机公钥和监控代码，校验 GPU 身份，确认空闲，再打包和收回。grade 需要目录内的授权记录、通过的 audit、生成验证和诊断。调用形式为 launch grade 加独立日志名、plan 名、gpu 名及与本轮授权绑定的 bupt-154-<计划 SHA256>。付款上限为本轮共享总量，已占用的位置不会再发送。每次请求保留原始响应和用量，不重试。按规范在本机调用北邮 deepseek-v4-flash，仅发送参考回复和待评回复，保留官方输入、评分解析、失败和空文本处理。LongTutor 固定 ba40af3b9e976f5960c42a15a645c0e9c3a7d718，复用原文件的 _grade_content_with_gpt。这里仅做 Content 单项，未跑全任务官方端到端 JSON 评测。裁判看不到完整个人历史，不可用裁判分数单独证明引用为真。

本次已授权的评分完成后可离线重放。下列命令不请求裁判。分析固定读取 plan02、gpu02 和 content。

~~~powershell
$env:PYTHONHASHSEED='0'
python -B -X utf8 -m "$m.analysis" replay01
python -B -X utf8 -m "$m.viewer" replay01
python -B -X utf8 -m "$m.test_reader" replay01 replay_ui01
~~~

summary.json 的六列顺序为四维均分、历史利用、策略匹配、连贯性、理解与难度、单独的整体分。win_tie_loss 为前一组比后一组的胜、平、负人数，如 M-B 计算 M 减 B。paired.jsonl 与逐条回复.csv 保留原文、原题和行号。网页为离线对照，不向外部传输学生信息。

## 2026-12-19 交付与补查入口

[配对说明和结论](../../../../outputs/pa_opsd/teacher420_20261219_r1/配对解释与验证结果.md) · [教师端对照](../../../../outputs/pa_opsd/teacher420_20261219_r1/pairs_review02/教师回复对照.html)。实际生成脚本和逐批输入保存在 plan02 与 gpu02/payload，评分入口快照在 source_snapshot。后续仅整理源码格式、关闭读文件句柄、增加回放与展示，归档不覆盖。pairs_review01 的选择框在窄屏越界，pairs_review02 沿用同一逐题结果修正，pairs_ui02 离线复验。附加入口均离线运行，目录名须另取。

~~~powershell
python -B -X utf8 -m "$m.explain" guide02
python -B -X utf8 -m "$m.check_guide" guide02 guide_test02
python -B -X utf8 -m "$m.reference_check" ref02
python -B -X utf8 -m "$m.tables" replay01
python -B -X utf8 -m "$m.review" replay01
~~~
