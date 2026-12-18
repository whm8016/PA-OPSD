# 真实辅导偏好在不同学生之间的迁移

[方案](../../../outputs/pa_opsd/tutor_balance_20261217_r1/预注册.md) · [文献](../../../outputs/pa_opsd/tutor_balance_20261217_r1/依据.md) · [单步实测](../../../outputs/pa_opsd/tutor_balance_20261217_r1/单步验证.md) · [三轮对照](../../../outputs/pa_opsd/tutor_balance_20261217_r1/三轮方案.md)

固定训练池。以 tutor_lineage 的 Qwen2.5-7B-Instruct + live3 为共同起点。tutor_forkkl 曾在另一批人上训练过三种候选。它们和 live3 在普通消息下的历史输出组成 48 × 4 份原稿。模型看不到原判、DK 解释、新评分或另一名学生的记录。试验使用真实生成的正负稿和固定的上游预测诊断。外部审稿者负责判定反馈，未训练提炼器。无特权教师 KL。

## 复核路径

- source.py 连接训练池、旧稿、DK 盲审和既有数学复核。先选 16 名学生各两份，再按首引一致性筛出 15 名，复核 30 份。smoke.dataset 额外排除有事实问题的 66 号。保存题面、原稿、实际生成 token 和边界。禁止重新编码取代生成编号。
- objective.py 在第一个不同词元到结束符上分别取平均对数概率之差。共同前缀仍参与条件计算，未单独承担预测损失。engine.py 在冻结的输出头上分块计算全词表交叉熵及隐状态导数，再回传全部 LoRA。输入嵌入查表留在 CPU，矩阵主体、LoRA 和输出头在 GPU。隐藏执行的 Windows 入口为 hidden.py。
- smoke.py 先核对零更新前向，再实际更新一次，重放无辅助输入。audit.py 在独立进程检查 392 个张量、位置、梯度、保存权重与回复。首次步长归约偏差见 check01.err，复测用 FP64 求范数，见 check02。
- influence.py 将 8 份训练经历分别从同一权重更新一步，每次重新读取全部好坏稿。另用相同梯度调整步长作敏感性检查。score.py 按问题与历史互斥分列，matrix.py 生成离线点击查看页。
- panel.py 排除整个前序验收池和训练题面。policy.py 负责类内排序与换入当前真实错稿。evolve.py 在五条路径各做三次全批更新，相同的模型和数据共享一次反向。每步记录每对原始词元、梯度、权重、监督量、LoRA 文件与散列。feedback.py 使用同一北邮网关判定新错误，不改模型原文。由校内 WLAN 的 DNS 解析网关名，进程内保留原 TLS 域名。
- verify.py 读取磁盘上的全部权重，核对每一步的父子关系、有效样本与生成记录，按同人同文散列去重、乱序。report.py 复用 tutor_admit 补充盲审与明确题号核对，保留未通过、触顶和缺分记录。历史风险为历史错误或无据推断，另列二者。官方 Content 没有参与。follow.py 可绑定已核实的进程 ID 运行，只有该进程结束且 done.json 存在才进入离线核对和补充评审。
- rerun.py 是针对 314 号混合错误的单独复测，先读取原第一轮相同权重，撤销当轮交叉风险稿的替换。第二轮真实生成、独立判定后，第三轮须有与原稿和判定绑定的复核清单。补充组不能作为全自动结果。

## 已执行的主要命令

从仓库根目录启动。路径是此次留痕。复跑先另建实验目录，保留配置、预案、绑定文件，按实际运行修改后缀。旧版命令生成的首轮失败结果保留。下列 review、evolve 和 report 阶段会调用北邮 API，复用既有记录时无需再次发出请求。

```powershell
$b='outputs/pa_opsd/tutor_balance_20261217_r1'
$m='scripts.experiments.tutor_balance'
$v='.codex_tmp/twins-cu128-1217/Scripts/python.exe'
$py=(Get-Command python).Source
python -B -X utf8 -m "$m.source" hidden "$b/review01"
python -B -X utf8 -m "$m.source" make "$b/inputs01" review01
& $v -B -X utf8=0 -m unittest discover -s tests -p test_tutor_balance.py
& $v -B -X utf8 -m "$m.hidden" smoke "$b/smoke02" inputs01
& $v -B -X utf8=0 -m "$m.audit" "$b/check02" smoke02
& $v -B -X utf8 -m "$m.hidden" influence "$b/influence01" inputs01 check02
python -B -X utf8 -m "$m.score" "$b/score01" influence01
python -B -X utf8 -m "$m.panel" "$b/panel01"
python -B -X utf8 -m "$m.matrix" "$b/matrix01"
& $v -B -X utf8 -m "$m.hidden" evolve "$b/fit01" $py
python -B -X utf8 -m "$m.report" hidden "$b/blind01" fit01
& $v -B -X utf8 -m "$m.rerun" hidden "$b/correct02" 2 $py
```

此轮实际由 follow 等待训练完成后调用 report.run，不能重复运行 report。保留训练完整性回执、匿名审稿列表、各类分母和调用账本。无需根据进程退出状态猜测报告是否完成，核对每阶段的回执和散列。

## 补充复核命令

```powershell
python -B -X utf8 -m "$m.lexical" "$b/lexical01"
python -B -X utf8 -m "$m.secondary" "$b/veto01"
& $v -B -X utf8 -m "$m.rerun" hidden "$b/correct03" 3 $py
python -B -X utf8 -m "$m.supplement" hidden "$b/extra01" report01
```

lexical 计算好坏稿词元频率差的余弦，未训练第二个模型。secondary 只对照本轮写死散列的匿名复核表，换一批输入时必须重新审查。correct03 需要与 correct02 原稿及 DK 判定散列对应的补充复核.json。supplement 先重新核验两轮监督与候选，用原先同人同文的判定，余下回复重新送北邮 DK。两个复测阶段与原自动换稿组分开存档。

[三轮结果](../../../outputs/pa_opsd/tutor_balance_20261217_r1/结果.md) · [AI 方法审阅](../../../outputs/pa_opsd/tutor_balance_20261217_r1/审阅.md)。全部 GPU 作业和本地补充审稿完成，未替换父代。训练和复测阅读页由 python -B -X utf8 -m "$m.reader" "$b/reader01" 生成，原稿与摘要见对应 JSONL。
