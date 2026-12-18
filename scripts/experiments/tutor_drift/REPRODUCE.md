# 7B 首次改词、盲审与数字干预的复算

从 D:/OPSD 开始，复用固定 LongTutor 文件、同名相邻归档及已回传模型状态。最少依赖见 [README](README.md)。不调用语义评分。以下对应 2026-12-16 已执行流程。复跑时使用新目录，并将所需的上游文件以只读副本放入相同相对位置。若只想复核，原目录可作为输入，给每个输出目录起全新名字。记录的命令列出的是归档名，不可覆盖成功或失败结果。

| 归档 | 主要输入和入口 | 可复核记录 |
|---|---|---|
| tutor_replay_20261216_r1 | inputs、train.tgz、run.sh、tutor_replay.joint | smoke 和 formal，verify2.py、auditformal01、evalformal01 |
| tutor_drift_20261216_r1 | train.safetensors、series.py joint | 按训练题五折、每折五种子，jointscore01、jointsplitstats01、jointcenterstats01 |
| tutor_drift_20261216_r2 | 公开 dev.jsonl、父代联合 42、formal 下四组权重 | penalty.py、plus2.py、branch.py、panel.py、view.py |
| tutor_digit_20261216_r2 | 相同父代与 live 权重 | digit.py、check_digits.py、credit.py、positions.py |

每次 GPU 作业由对应目录中的 runplus.sh 在北邮工作区启动。主实验是 tutor_replay 的 run.sh smoke 和 run.sh formal。首分歧及单数字实验是两个独立的新目录，前者运行 tutor_drift.plus2，后者运行 tutor_drift.digit。两者均先 bash runplus.sh smoke，回传核验后再 bash runplus.sh full。均用真实 generate，批量 4，max_new_tokens 192，贪心。不替换上游裁判或调用 API。实例端口与 PID 是历史记录。重跑前核对当前实例，不能直接沿用旧启动文件。旧实例监控依赖指定 UUID、端口、归档名和哈希。后台静默方式见运行目录下 hidden.py、node.py 与 runextra2.py。早期 trace.py、plus.py 为失败版本，只留档。

正式复核读取 140 个父代回复的词元路径。GPU 实际重放应用模型的 1.05 重复惩罚，包括左填充、提示和已生成前缀。主判定用同一设备的完整增量。CPU 反事实用已见词掩码、可训练词表分数和其余词表的已处理最大值重算。正分除以 1.05 时复用单精度倒数乘法。[数值核查](../../../outputs/pa_opsd/tutor_drift_20261216_r2/diagnose02/results.json)列出 CPU 不同舍入方式。位置与新词都相同才算复现。检查无变化者，分歧后不把父代后文当成新模型输出。

以下每行是脚本名和参数，用 README 的 Invoke-TutorDrift 函数运行。将函数中的 $d 指向相应新工作目录。check_full03 和 check_smoke03 为 panel.py 固定依赖。先将已有盲审标注复制到新目录下的 labels01/review.txt。每个匿名编号只能有一个标签。原文与编号映射分别存于 check_full03/offline/blind.jsonl 和 mapping.json。全量清单锁定后按 63 道题核算。编号不依赖模型组名。通过给相同学生的相同原文重用标签保持配对。

~~~powershell
# tutor_drift_20261216_r2
Invoke-TutorDrift diagnose diagnose02 ''
Invoke-TutorDrift branch check_smoke03 smoke
Invoke-TutorDrift branch check_full03 full
Invoke-TutorDrift citations references01 check_full03
Invoke-TutorDrift panel panel01 full
Invoke-TutorDrift panel math01 'full panel01 labels01/review.txt'
Invoke-TutorDrift audit_math sensitivity01 ''
Invoke-TutorDrift view view01 'panel01 math01'

# tutor_digit_20261216_r2，先复制约定、梯度归因和同前缀检查三份文件
Invoke-TutorDrift credit creditshort02 short
Invoke-TutorDrift credit credit01 full
Invoke-TutorDrift positions positions01 ''
Invoke-TutorDrift check_digits check_smoke smoke
Invoke-TutorDrift check_digits check_full full
~~~

credit 逐步保存目标分数梯度屏蔽前后的值、每批行号、更新量及权重。相同五个种子分别复算完整、指定屏蔽及二十个配对的随机位置控制，两类随机控制分别屏蔽对应目标列和数字 7 列。positions 固定父代第一次正确引用的每个前缀，逐一检查 0 至 9 的增量。数字干预在独立生成的历史编号左括号之后只还原某一列。check_digits 额外验证所有已生成位置与独立正则匹配，第一次变化必须有相同前文下的真实分数变化，任一处不符即终止。结果见 check_full/results.json、diff.jsonl 和 citations/metrics.json。

本机运行 17 项联合测试，包含微型 Qwen2 PEFT 实际生成、半精度输出钩子、直接梯度、词表质量、首分歧边界、GPU 与 CPU 并列分数及盲审分母。入口为 pytest tests/test_tutor_digit.py tests/test_tutor_joint_panel.py tests/test_tutor_drift.py tests/test_tutor_trace.py tests/test_tutor_replay.py tests/test_tutor_replay_joint.py -q。
