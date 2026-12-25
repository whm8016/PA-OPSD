"""Format the paired development comparison from the immutable result bundle."""

import json

from . import ARMS, R, read, rows
from .grade import C, budget, last


def write():
    root = R / "final01"
    a = read(root / "paired.json")
    allrows = rows(root / "responses.jsonl")
    assert len(allrows) == 140
    d = a["groups"]
    p = a["pairs"]
    assert all(v["success"] == 140 for v in d.values())
    assert all(last(j) == j["judgment"] for line in allrows for j in line.values())
    assert tuple(a["budget"]) == budget()
    calls = [read(v) for v in C.glob("*.claim")]
    assert sorted(x["seq"] for x in calls) == list(range(1, len(calls) + 1))
    assert len(set(x["slot"] for x in calls)) == 560
    tt = a["accounting"]["content/calls"]
    print(tt)
    labels = dict(
        zip(ARMS, ["原参考续训", "DeepSeek 示范", "联合自蒸馏", "联合加审稿"])
    )
    scores = ""
    pairs = ""
    table = [["续训方法", "历史", "策略", "连贯", "易懂", "均分", "总评"]]
    for name, label in labels.items():
        s = d[name]
        v = s["avg"]
        row = [label] + [f"{v[i]:.3f}" for i in [1, 2, 3, 4, 0, 5]]
        table.append(row)
        scores += "|" + "|".join(row + [str(s["cap"])]) + "|\n"
    for name, details in p.items():
        x, y = name.split("-")
        z = details["mean4"]
        l, h = z["ci"]
        pairs += f"|{labels[x]} 减 {labels[y]}|{z['mean']:+.3f}|[{l:+.3f}, {h:+.3f}]|{z['win']} / {z['tie']} / {z['loss']}|{details['text']['mean']:+.3f}|{details['image']['mean']:+.3f}|\n"
    summary = f"""## 140 人的首次教学正文

每组对同一开发集 140 人各生成一次。四组样本、顺序、公开消息、预测诊断、策略和推理参数相同。开发集不接入外部教师。每组 140 份评分均有效，未剔除长度到顶或低分样本。每维 1 到 5 分。均分为历史利用、策略贴合、连贯、易懂四项的算术平均。总评是裁判独立给出的 overall。到顶仅表示生成了 192 个词元。

|续训方法|历史|策略|连贯|易懂|四维均分|总评|到顶人数|
|---|---:|---:|---:|---:|---:|---:|---:|
{scores}
|同一学生配对|均分差|按题号重抽 95% 区间|升 / 平 / 降|纯文字 86 人差|图占位 54 人差|
|---|---:|---:|---:|---:|---:|
{pairs}
主比较是加审稿与联合，次比较是示范与原参考。其余为方案间探索。按 92 个当前题号有放回抽样 20000 次，每次保留同题下所有人再算人均差。单种子区间不覆盖训练波动、裁判波动或多重比较。子组按题面有无图片占位划分，不代表有图像输入。

## 实验到底改变了什么

从同一份 420 人 SFT 过的 Qwen2.5-7B 重新出发，固定其中 128 人各训一轮，32 次更新。原参考组继续学原数据的参考正文。示范组将其中 115 份换成完整的 DeepSeek 示范，另 13 份因截断沿用原参考。两组直接学正文。联合组一半学原参考，一半学冻结的同源教师在学生现场采样前文上的逐词分布。教师额外看数学切入点和过滤过的参考片段。

审稿组只在联合组教师侧增加旧稿反馈。128 份意见中 74 份引文可定位、31 份保留、12 份引用未定位、11 份截断。只加了第一类。反馈针对续训前的旧稿，未对每个训练步的现场采样重新问 DeepSeek。没有外部模型全词表概率，没有直接检验强教师逐词 OPD 对 OPSD。没有评测多轮学生学习增益。

## 历史引用要查原始记录

|每组 140 人|明确旧题号|卡片外题号|完整记录也没有|答错题号与肯定词同现|出现回顾用语|
|---|---:|---:|---:|---:|---:|
|原参考|127|22|16|16|135|
|示范|1|0|0|0|138|
|联合|137|6|5|22|139|
|联合加审稿|138|5|3|18|140|

表内为事后排查人数，各列重叠。显式题号只数方括号中的数字并排除本题。完整记录包括同时间戳，未将同时间戳作为可用历史。肯定词只查首个句号或叹号之前，要求同一段提到严格在先且只答错过的题号，见[触发原句](praise_flags.jsonl)。回顾用语查“以前、刚才、之前、曾经、上次、过的、还记得”。关键词只能发现线索，不能覆盖未写题号的错误归因。示范组几乎不写题号，不能把零命中解释成零编造。

- 开发第 2 条，旧题 [244] 的结果是错误。原参考、联合、联合加审稿都说做得非常棒。示范组引用了旧方程，并说可能卡在去括号。学情没有步骤，哪一步出错仍是猜测。更稳妥的引导是“上次也有括号。先只展开左边的 4×(□−2)，4 要分别乘哪两项？”
- 训练 128 份原参考中，62 份写了可引列表之外的题号。其中 31 份能在更早记录中找到至少一条，33 份至少有一条仅和当前题同时间，重叠 2 份。基线初稿另有 11 份引用了完整记录里不存在的题号。前一类可测试检索补回，后一类需要核验来源。仅凭同时间戳不能确认作答先后。
- 训练题 [448] 缺图。审稿有时要求先确认垂直关系，有时直接断言 AE 垂直于 CD。第 10 条审稿批评推测学生画过图，却建议写学生用了枚举法，记录同样没有证明。保留这些真实噪声来评价本次引文筛选，后续需分别核实原错误和建议的正确性。

## 下一步

保留 OPSD 和自进化。下一次仍用固定 128 人，先固定同一批 DeepSeek 示范作两组的 CE 目标，再比较纯 CE 与加同源教师 KL。这样控制示范质量，检验 OPSD 的额外作用。把历史题号、对错、解法证据、数学关系和缺图条件做成[候选规则](evolution_candidates.json)。按新题验证纠错是否成立、是否增添新错，撤掉经验后检查首答。通过后再考虑继承和 420 人对比。这里没有继承新权重或启动追加训练。

## 核验与成本

[审阅](审阅.md) · [训练稿对照](初稿、示范与审稿.html) · [开发逐条](final01/开发集四组首答.html) · [配对数据](final01/paired.json) · [训练反馈分类](review_topics.jsonl) · [原始历史核验](history_dev.json)。

教师 267 次尝试含 11 次补发，已返回 232149 个词元。Content 独立记账 {a["budget"][0]} 次，含 {a["budget"][1]} 次重试，回包报告 {tt["usage"]["total_tokens"]} 个词元。两者均使用北邮 deepseek-v4-flash。失败未回包的用量不可知。相同教师与裁判可能存在风格偏好。诊断是固定输入，离线 Macro-F1 0.7227，四组相同。未调用封存集。
"""
    with (root / "body.md").open("x", encoding="utf8") as f:
        f.write(summary)
    with (root / "table.json").open("x", encoding="utf8") as f:
        json.dump(table, f, ensure_ascii=False)


if __name__ == "__main__":
    write()
