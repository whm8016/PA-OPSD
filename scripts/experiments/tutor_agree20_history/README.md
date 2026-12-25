# 旧教师四组的独立补充复核

2026-12-20。复用[原 24 人抽样计划](../../../outputs/pa_opsd/tutor_agree20_20261220_r1/抽样计划.md)和[统一判据](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/复核约定.md)。这是对复核可重复性的补充，不能用来报告模型效果。仅本机 CPU，新增训练、前向、裁判 API 和封存集使用均为零。

- 来源为旧 dk_teacher128_20261220_r1 的 h0 对应 joint01，hc 对应 continue01，hd 对应 demo01，hf 对应 feedback01。从四组各自的 140 名开发学生中按同一固定清单取 24 人，共 96 人次，21 道文字题。保留所有预定样本，含截断和空回复。
- 旧实验只读取 result/responses.jsonl、payload/dev.jsonl、技术回执 verified.json、returned.json、result/done.json。对照原始原文摘要、生成记录、公开输入、词元、结束符及同一 420 人 SFT 起点逐一核验，不开裁判或查看官方评分。
- [主链第三批](../../../outputs/pa_opsd/tutor_agree20_20261220_r1/lock03/locked.json)只读。相同题号与完整原文复用已有二审，剩余按原机制去重、以摘要排序并用固定种子 20262220 打散。只展示题面、独立验算及原始回答。复核者不得查看 private 文件和第一位记录。
- 每条判断保存稿号、数学与代答双码、连续原文摘录、判断理由。读稿后仅锁定。后续合并须等主链 18 组完全锁定。补充四组不得计入主结果。封存输出只含新增判词，复用项在独立索引中以原始绑定键回查。后续主链可能与这个独立分支产生相同原文，到时另报交集和冲突，原封不动保留两边的锁定文件。

在仓库根目录执行。输出位于 [独立目录](../../../outputs/pa_opsd/tutor_agree20_history_20261220_r1/)，每次重跑使用新阶段名。

```powershell
python -B -X utf8 -m unittest scripts.experiments.tutor_agree20_history.test_branch -v
python -B -X utf8 -m scripts.experiments.tutor_agree20_history deal deck01
python -B -X utf8 -m scripts.experiments.tutor_agree20_history read deck01 1 8
python -B -X utf8 -m scripts.experiments.tutor_agree20_history lock lock01 deck01 batch01.tsv
python -B -X utf8 -m scripts.experiments.tutor_agree20_history verify lock01
```

第一行复制本批 header.tsv，其余依次为稿号、双码、摘录和理由，以制表符隔开。验收仅打印完整性计数。本程序没有比较和揭盲入口。
