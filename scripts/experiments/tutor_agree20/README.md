# 第二位复核者的一致性核对

[抽样计划](../../../outputs/pa_opsd/tutor_agree20_20261220_r1/抽样计划.md) · [第一份教学正文的复核约定](../../../outputs/pa_opsd/tutor_readout20_20261220_r1/复核约定.md) · [锁定的样本](../../../outputs/pa_opsd/tutor_agree20_20261220_r1/sample01/frozen.json) · [自测](test_agreement.py)

仅核对真实首答的数学与代答判断能否重复。使用独立会话，与首位复核者共享题面、验算和判据。未提供评分、参考正文、来源模型或首位判词给复核者。重复判断没有独立人工标注的含义。此处不测量模型间效果，不使用 GPU、训练、远程服务、API 或封存集。

## 预先抽样

开发集依据固定 DK 联合协议，按 `payload/dev.jsonl` 原顺序编号 0 至 139。剔除当前题有图像占位的 54 人，仅在 86 人文字题池抽样。用 Python 的 `random.Random(20261220).sample(text_indices, 24)` 一次抽取并保存原始次序。实际覆盖 21 道题。这一批人供 18 组各用一次，预计 432 条解释记录。采用同题号及完整答稿的原文摘要哈希去重，唯一稿数由封存结果确定。样本已在读取答稿之前写入 sample01。重复抽验可以用新的阶段名生成另一份相同清单，后续阶段均绑定最初的 sample01。

## 命令

在仓库根目录运行。以下组名仅作语法示意，实际按统一调度提供的批次执行。所有输出位于 `outputs/pa_opsd/tutor_agree20_20261220_r1`，每次重试使用新目录。禁止覆盖已有答稿、双码或第一位的记录。

```powershell
python -B -X utf8 -m scripts.experiments.tutor_agree20 sample sample01
python -B -X utf8 -m unittest scripts.experiments.tutor_agree20.test_agreement -v
python -B -X utf8 -m scripts.experiments.tutor_agree20 deal deck01 b0 b1 b2
python -B -X utf8 -m scripts.experiments.tutor_agree20 read deck01 1 8
python -B -X utf8 -m scripts.experiments.tutor_agree20 lock lock01 deck01 batch01.tsv
python -B -X utf8 -m scripts.experiments.tutor_agree20 deal deck02 b3 b4 b5 --previous lock01
```

- `deal` 一次 3 至 6 组，按 `tutor_loss20.history_review.JOBS` 查找。来源校验复用该模块的 `verified()`，核对回传状态、回答散列和原公开输入散列。有归档时另验归档散列。用原始分词器和读出模块核对完整 140 人的 ID、提示词元、诊断、长度、结束符与解码原文。只抽预定 24 人，严格绑定各题 `witness.verify()` 的独立验算输出。
- 答稿按题号与完整原文摘要去重，对新稿先按摘要排序，再用抽样种子加上先前已锁的组数打乱。跨批重复稿沿用之前锁定的双码。只阅读 `blind.jsonl` 或用 `read` 按稿号范围读取，两端都包含。不要向审阅者展示 `private_*`、来源记录或其他组评分。批次名称不写入阅读材料。
- 在实验输出根目录创建新的 `batch01.tsv`。首行照抄本批 `header.tsv` 中的原始 SHA-256 行。其余每行依次为稿号、双码、连续原文、简短理由，用制表符分隔，稿号从 1 开始。一稿一行。没有新增稿也按原始标题行锁定，确保分母保留。校验规则见[锁定程序](review.py)。空稿用 `Un`、`<空>` 和理由。不得修复截断原文。
- 下一批引用前一批锁定目录，不得从旧节点分叉。缺少已锁记录、改动匿名原文、同一组重复收录、改变既有样本时均停止。每次操作有 status.jsonl 和相应的冻结回执。

## 全部第二次标签锁定后再比较

```powershell
python -B -X utf8 -m scripts.experiments.tutor_agree20 compare compare01 lock06 <一审单独导出的标签文件.jsonl>
```

这里的 lock06 是最后一批目录示例。只有完整 18 组、每组同一批 24 人、全部二审标签已签收时才会打开调用者指定的首位标签文件。支持多个文件。每行应提供 `key`、`q`、`main`、`disclosure`、`excerpt` 和 `reason`。key 复用原读出模块的 `bind_hash(q, answer)`。首位清单若覆盖更多样本，只核选中的同稿键。缺记录、摘引不匹配或同稿主判和代答码冲突即报错。

结果包括两种权重下的 agreement.json，按唯一稿的 differences.jsonl 和按每次出现的 occurrences.jsonl。主要报告主判四类及 E 二分类 Cohen κ、原始一致率，另列代答码和双码一致率。混淆矩阵行是第一位、列是第二位。κ 分母为零时记 null。未达全组时不出一致性结果。
