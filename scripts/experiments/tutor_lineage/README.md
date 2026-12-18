# 同一道旧题，两种真实作答结果

入口按执行顺序排列。此次使用固定联合 42 的 Qwen2.5-7B-Instruct、公开提示、冻结的上游预测诊断和策略。部署只生成一次中文讲解。强制前文的诊断探针另列。无新增语义 API 或封存集。所有正式结果都来自模型原稿。

- [结果与审阅](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/结果.md) · [预注册](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/预注册.md) · [位置检查](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/位置复核约定.md) · [数学约定](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/数学复核约定.md) · [论文边界](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/论文与方法边界.md)
- [每份原稿](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/view01/同题两人.html) · [权重核对](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/verify02/verified.json) · [训练抽样](../../../outputs/pa_opsd/tutor_lineage_20261216_r1/signals01/signals.json)

## 数据和执行

pack.py 从 lesson_rank_20261216_r1/pack01 只取公开提示。逐人比对联合 42 留存的 prompt token，核验学生、当前题号和当前题干在训练及开发间互斥。可见历史严格在当前题之前，旧题有冲突则不用。配对同时匹配当前题和旧题的题号与题干，各取一名旧题做对、做错的学生。没有合成学生、篡改正误、使用开发集训练或引入参考解答。训练视图 178 名来自原定 420 人，开发保留全 140 人。训练输入本身的排序和统计也有预测信息。

北邮 21592。当前实例和远端共享目录按接入指南核验。本机新增归档在 %LOCALAPPDATA%/OPSD/outputs/pa_opsd/tutor_lineage_20261216_r1，项目 outputs/pa_opsd 同名路径为联接。此前 D 盘剩余约 20 MB。历史结果完全保留。CPU 重算需从 D:/OPSD 根目录执行，在路径解析前不要把输出目录替换成 C 盘路径，否则找不到相邻的历史归档。

远端每个执行阶段都保存独立 packet.tgz。参照同阶段 launch.json、run.log、exitcode、return.tar、returned.json 和 result 复核，access.jsonl 记录轮询。隧道守护的 SSH 与 SCP 子进程均使用 CREATE_NO_WINDOW。ship.py 从 tutor_repair 的 runner.py 生成只含装载、核验与生成的 engine.py，固定原始 runner 和 task 哈希。旧 fork01 远端在 tutor_inherit_20261216_r1 下，读取其 capture01、smoke01。新阶段在 tutor_lineage_20261216_r1 下。capture01 的 engine 配置默认批量字段沿用 4，实际生成参数为 16，见 learn.py、setup.json 和日志。后续 smoke02 与 fit01 的字段已统一。旧 smoke01 在第一次训练前向显存不足，未进行优化。保留旧版本与失败记录。

原始执行方式为以下顺序，各入口均使用 Python 模块 scripts.experiments.tutor_lineage 下的名称，access 复用 scripts.experiments.tutor_inherit.access。只能在核准当前 SSH 端点、核验环境并准备新的输出目录后重跑，历史阶段禁止覆写。run.sh 用独立运行环境，GPU 作业应通过 ship hidden 入口提交，不在登录终端直接启动。新实验复制配置时须变更运行根、端口及依赖的相对路径，不自动创建或释放实例。

| 阶段 | 入口 | 产物 |
|---|---|---|
| 实例核对 | access hidden 运行目录/access01 | 主机、空闲显存、环境及联合 42 哈希 |
| 原单步复测 | ship hidden 运行目录/fork01 start | 无更新，原批第 4 词元与 6 段 CE |
| 数据 | pack 运行目录/panel01 | 公开消息、配对索引、清单 |
| 父代读出 | ship hidden 运行目录/capture01 start | 训练 178 人的前 48 词元，开发 140 人最多 192 词元 |
| 短批 | ship hidden 运行目录/smoke02 start | 真实一步，8 名训练及 16 名开发学生，含直接梯度与前后读出 |
| 正式 | ship hidden 运行目录/fit01 start | 四组各 18 步、每代收据和适配器、逐人原稿 |
| 位置 | ship hidden 运行目录/order01 start | 同题两人原序、共同题置首、置尾，另存指定前文的分数 |
| 回传 | retrieve hidden 权重目录 fit01 live1 live2 live3 等 | 逐份 SHA256、权重，配置见同代 result 子目录 |
| 完工 | handover hidden 运行目录 check 或 notify | 核对归档、权重、空闲进程和队列，人工释放提醒 |

## 训练审阅

learn.py 的 forward 使用左填充和真实 position_ids。拼接提示与目标去掉最后一个词元，取最后 T 个 logits 监督 T 个标签。左侧无效标签 -100，逐人归约后等权。每一步同步计算 4 对 8 人，未做额外梯度累积。配对约束和分析梯度见 skill.py 的 objective 和 gradcheck。目标全句含标点，有效损失不覆盖后续教学内容与诊断。冻结副本仅审计。零 dropout、激活检查点、BF16 计算、FP32 LoRA，原 196 个投影矩阵共 392 个参数张量，AdamW 学习率 2e−5、权重衰减零、裁剪 1。每组从父代重新装入，组内保留优化器状态。核验原始借用与转换后的程序请以各自 packet.tgz 为准。

普通 CE 动态组也用同一类配对训练数据。冻结仍更新学习者参数，只固定训练反馈。一次训练组的中途读出从未用于调整训练。选择只访问训练学生原稿与旧题结果。生成按固定顺序、批量 16、贪心，无外部分类器和输出改写。动态两组实际各多生成两轮训练原稿，冻结和合并组可复用父代贪心稿，训练预算相同，实际生成成本不等。

## 本机离线复核

在 PowerShell 中运行。以下命令不连接北邮。对依赖已归档文件的阶段保留原数据不变，新目录名仅示例。先确认没有同名输出。

~~~powershell
$o = "outputs/pa_opsd/tutor_lineage_20261216_r1"
$m = "scripts.experiments.tutor_lineage"
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_tutor_lineage.py
python -B -X utf8 -m "$m.check" "$o/check_again" smoke02
python -B -X utf8 -m "$m.baseline" "$o/base_again"
python -B -X utf8 -m "$m.evaluate" "$o/eval_again"
python -B -X utf8 -m "$m.ceiling" "$o/ceiling_again"
python -B -X utf8 -m "$m.mechanism" "$o/signals_again"
python -B -X utf8 -m "$m.position_check" "$o/position_again" order01
python -B -X utf8 -m "$m.weights" "$o/weights_check_again"
python -B -X utf8 -m "$m.math_review" "$o/mask_again"
python -B -X utf8 -m "$m.math_review" "$o/math_again" "$o/数学标注.txt"
python -B -X utf8 -m "$m.show" "$o/view_again"
~~~

mechanism、math_review 的计分阶段和 show 固定引用 eval01 等已经核对的原始结果，复跑输出请逐项对比。数学标注由 Codex 阅读原文后给出，程序只按内容哈希和行号回连，不能自动再生主观判断。每个标签的人工解释在 scored.jsonl。位置检查的原序采用 44 行配对批次，和全体 140 人批次组成不同，需分开比较。
