# 同一批示范再给教师看，或请 DeepSeek 审阅学生当场的回答

[本次实验](../../../outputs/pa_opsd/dk_privilege25_20261221_r1/)只考察研究一的首答。3.191 是两轮 420 人后的学生，第一轮 SFT420 冻结为教师。与历史 3.296 相同的 115 份原版 DeepSeek 示范、13 份原稿回退进入 CE。每组从 3.191 独立续训固定 128 人，批量 4，种子 42，AdamW 5e-5，32 步。正文及 EOS 的 CE 和当前模型采样前缀上的正向 KL 各占一半，各自在有效词元内等权，按人平均。历史 3.191 和 3.296 均在联合训练中用过开头八词元三倍权重。

- 等权对照复用 main24 的 equal_fit02，只补开发集 Content。
- 示范组沿用等权对照的教师备课，追加 115 份对应示范，另 13 人备课不变。
- 实时纠错组沿用等权对照的备课。每批采样后，由本机调用北邮 DeepSeek V4 Flash 审查当前稿。仅当正常结束、原文可定位且含改法时，才把意见追加给教师。逐字命中只验证引用，不保证数学正确。保留、未决和无效意见回退原备课。原始 CE 和整篇 KL 范围不变。
- 两项主比较分别减等权对照。与历史 3.296 的差包含位置权重变化。实时纠错组与示范组独立，无法估计二者交互效应。复用已匹配的 140 人公开输入，固定诊断和策略，贪心 192 词元。报告官方 Content 和按 92 道题重抽的配对差，单种子，封存集关闭。评分上限 468 次，审稿上限 152 次，含重试共 620 次。短批只验流程，首批完全相同的审稿复用缓存。

## 执行记录

从仓库根目录运行，端口与 UUID 仅对当时核验的北邮实例有效。重跑先换独立目录并确认当前设备。init 检查原样本、时间、题目交集及权重并冻结计划。start 用隐藏 Windows 进程调度，传输继承 SSH 严格主机校验与无窗口设置。

```powershell
python -B -X utf8 -m scripts.experiments.dk_privilege25.run init
python -B -X utf8 -m scripts.experiments.dk_privilege25.run start run demo 01
python -B -X utf8 -m scripts.experiments.dk_privilege25.run start grade equal equal_fit02 equal_score01
python -B -X utf8 -m scripts.experiments.dk_privilege25.run start run live 01
python -B -X utf8 -m scripts.experiments.dk_privilege25.run start monitor grade
python -B -X utf8 -m scripts.experiments.dk_privilege25.run start monitor idle01
python -B -X utf8 -m scripts.experiments.dk_privilege25.summary paired01 equal demo live
python -B -X utf8 -m scripts.experiments.dk_privilege25.review_audit
```

各组 smoke 为 4 人一步验收。fit 目录的 payload 是实际输入和源码，result 内有采样、梯度、响应和权重，verified.json 为回传复核。reviews 保存批注和用量，content 记录官方请求、评分和重试。paired01 保存逐人配对及统计。

[实测结果](../../../outputs/pa_opsd/dk_privilege25_20261221_r1/结果.md) · [训练审阅](../../../outputs/pa_opsd/dk_privilege25_20261221_r1/审阅.md) · [原汇报第 29–32 页](../../../docs/LongTutor_OPSD_阶段汇报_20261221.pptx)。原备课等权对照 3.198，教师加读同题示范 3.168，加读实时批注 3.134。三组各评满开发集 140 人，两项配对区间均跨零。
