"""Construct train-only demonstration and identify unsupported reference sentences."""

import json
import re

BRACKET = re.compile(r"\[(\d+)\]")
SENTENCE = re.compile(r"[^。！？!?\n]+[。！？!?]*")


def make(gold, notes):
    if not all(gold[k] == notes[k] for k in ("public", "prediction", "id")):
        raise ValueError("misaligned inputs")
    prompt = gold["public"][1]["content"]
    qid = re.match(r"当前题\n\[(\d+)\]", prompt).group(1)
    history = json.loads(prompt.split("学情记录\n")[1].split("\n预测诊断")[0])[
        "可引用历史"
    ]
    good = {h.splitlines()[0][1:-1] for h in history if h.endswith("结果: 正确")} - {
        qid
    }
    visible = {h.splitlines()[0][1:-1] for h in history} - {qid}
    spans, demo = [], []
    for m in SENTENCE.finditer(gold["content"]):
        refs = set(BRACKET.findall(m.group())) - {qid}
        if refs - good:
            spans.append(m.span())
        else:
            demo.append(m.group())
    note = notes["teacher"][1]["content"]
    if not note.startswith(prompt) or "你是一位亲切的小学数学老师。" not in note:
        raise ValueError("unknown teacher")
    math = note[len(prompt) :].split("你是一位亲切的小学数学老师。")[0].strip()
    guide = (
        "可用于回顾成功经验的题号仅有"
        + "、".join("[" + q + "]" for q in sorted(good))
        + "。从中选与本题最相关的一题，准确说出两题共同的数学关系，不能推测学生用过哪种解法。"
        if good
        else "没有可核实的异题成功记录。直接结合当前题引导，禁止称赞以前的表现或回忆旧题。"
    )
    teacher = [
        gold["public"][0],
        dict(
            role="user",
            content=prompt
            + "\n"
            + math
            + "\n教学示范中可参考的片段（仅供备课）\n"
            + "\n".join(demo)
            + "\n请按给定学情和指定策略写给学生。历史事实只以学情记录为准。"
            + guide
            + "保留清楚的数学解释和分步提示，最后让学生自己完成下一步，不直接给出答案。",
        ),
    ]
    return dict(
        **gold, teacher=teacher, spans=spans, good=sorted(good), visible=sorted(visible)
    )


def target_mask(offsets, spans):
    return [
        int(not any(l < end and start < r for start, end in spans)) for l, r in offsets
    ] + [1]
