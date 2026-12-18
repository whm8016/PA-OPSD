# LongTutor 7B 从本人有错回复中学习后文

从 D:/OPSD 执行。实验目录为 [tutor_continuation_20261216_r1](../../../outputs/pa_opsd/tutor_continuation_20261216_r1/预注册.md)。保留了初始计划、样本名单、代码快照、实际启动包、训练轨迹、权重回执、逐题生成、评分及失败尝试。目录名和端口检查对应此次运行。复跑另建本地和北邮目录，同时对应修改 ship、retrieve 和 handover 的目录白名单，以及续跑时的阶段标识，勿覆写旧文件。

前置依赖为 [tutor_inheritance](../tutor_inheritance/README.md) 的 probe02、short02 和两次 audit，复用 tutor_transfer 的 phase03 实际生成与原 LoRA，模型为 Qwen2.5-7B-Instruct。screen 从 tutor_lineage 固定 420 人中排除已用人题后找确认学生。access01/checked.json 沿用同一已核验实例。正式启动前先复验端口、GPU UUID、SSH 和 SCP 无窗口。每个 start 在空闲时提交一次，监视到结束，回传非权重结果。断线后若 launch.json 已存在，用 watch 接续观察。任何非零返回或审计不通过均应先排查。无自动关机和语义 API。

```powershell
$b='outputs/pa_opsd/tutor_continuation_20261216_r1'
$m='scripts.experiments.tutor_continuation'
python -B -X utf8 -m "$m.screen" "$b/screen01"
python -B -X utf8 -m "$m.ship" hidden "$b/check01" check
# k 依次为 1、2、3，每步核对完再递进。第四次 k=4，stage 为 static01。
$k=1
$stage='cycle01'
python -B -X utf8 -m "$m.plan" "$b/${stage}_in" $k
python -B -X utf8 -m "$m.ship" hidden "$b/$stage" start
python -B -X utf8 -m "$m.audit" "$b/audit_$stage" $stage
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights0$k" $stage live
# 对照阶段的 retrieve 使用下面的标签替代 live
python -B -X utf8 -m "$m.retrieve" hidden "$b/weights04" static01 frozen once shuffled replay ce first shift
python -B -X utf8 -m "$m.dev" "$b/eval01_in"
python -B -X utf8 -m "$m.ship" hidden "$b/eval01" start
python -B -X utf8 -m "$m.dev" "$b/audit_eval01" eval01
# panel 分别为 confirm 和 dev
$panel='confirm'
python -B -X utf8 -m "$m.blind" "$b/blind_$panel" $panel
python -B -X utf8 -m "$m.score" "$b/score_$panel" $panel
python -B -X utf8 -m pytest -q tests/test_tutor_continuation.py tests/test_tutor_inheritance.py
```

前两轮审核通过后，仅读 34 名 studentA/B 的 live_train 原稿。按[判据](../../../outputs/pa_opsd/tutor_continuation_20261216_r1/复核口径.md)手工写入 cycle01_review.json、cycle02_review.json，键为学生编号，值为原文中唯一连续错误片段和理由。plan 核验上一代、原词元边界和哈希，记录旧稿回放。模型及 Adam 连续状态由同一远端目录的上一轮保存文件恢复。state.pt 只供续跑，回执存哈希。worker 调用已固定的 learn.forward 和 tutor_inheritance.loss。全程不改推理结果。

blind 每人同文去重，匿名展示。先写各自 panel_marks.json，键为匿名序号，值为标志和理由，再运行 score。配对按实际学生，留存截断与失败。本机复核使用已保存的标记，欲独立审核需重新盲标。正式评测应按项目要求另行授权。所有回传哈希核验和空闲检查后才可运行 handover hidden 指向运行根目录加 notify，由用户手动释放。

### 归因与展示

同样使用 python -B -X utf8 -m "$m.模块名" "$b/输出名"。overlap 写 overlap01，exposure 写 exposure01，timeline 写 timeline01。三轮完成后才能执行，前者核查 68+18+62 人时间边界和题目重合，后两者只读训练反馈池。所有适配器落盘后 reconcile 写 reconcile01，逐张量比较同序回放与在线训练。评分完成后 subset 写 subset01，view 写 view01。subset 为识别既往见题影响的补充分析，主分母不变。view 同人对照保留全部原文。时间和错误片段的自审见实验目录。

by_question 写 question01，按题等权并记录单题影响，属于事后分析。verify 写 verify01，将 756 条原稿、标注序号、学生、首句、展示页、统计和报告表逐条复算。reconcile01 因大向量余弦数值越界已停用，以 FP64 版 reconcile02 为准。详见[结果](../../../outputs/pa_opsd/tutor_continuation_20261216_r1/结果.md)。
