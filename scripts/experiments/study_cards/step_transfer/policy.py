"""A retrieval-and-writing policy. Inputs are an ordinary public card and a frozen answer."""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from ..grounded_opd.fallback import inspect
from ..lesson_rank.features import BRACKET
from .actions import ACTIONS, features, stem, supported
from .metric import load, norm, predict, read, sha, task, write


def qid(record):
    return re.search(r"^\[(\d+)\]$", record, re.MULTILINE)[1]


def stamp(r):
    return datetime.fromisoformat(r.split("\n时间: ")[1].splitlines()[0])


def cue(k, t):
    hints = {
        "error": ("加数", "被减数", "减数", "加法", "减法", "个位", "十位"),
        "ratio": ("倍", "甲", "乙"),
        "division": ("商", "除数", "余数"),
        "count": ("搭配", "套餐", "排队", "排成一排", "接力", "选择"),
        "parallelogram": ("面积", "高", "平行四边形"),
        "path": ("最短路", "路线", "走法", "道路"),
        "speed": ("相遇", "同时", "速度", "每分钟"),
        "surplus": ("还多", "还剩", "还缺", "还差", "每人"),
        "age": ("年龄", "今年"),
        "diag": ("对角线",),
        "reverse": ("一半", "第一次"),
    }
    return next((w for w in hints.get(k, ()) if w in t), None)


def bridge(k, r):
    name = ACTIONS[k][2]
    t = stem(r)
    ref = f"[{qid(r)}]"
    old = cue(k, t)
    if k == "parallelogram" and "面积" in t:
        return f"还记得你答对的{ref}吗？那道题涉及平行四边形的面积，底和高要配对，这里也要用到这个关系。"
    if k == "error" and old in ("加数", "被减数", "减数", "加法", "减法"):
        return f"你做对过{ref}。那道题里有“{old}”，这次也有一个数出了差错。两道题都可以先比较正确算式和错误算式。"
    if k == "transfer":
        return f"还记得你答对的{ref}吗？东西从一处移到另一处，总数不变。现在咱们再看看两边的差会怎样变。"
    if k == "parallelogram" and not re.search("高|垂直", t):
        return f"你在{ref}里认出了平行四边形。这次咱们用它的两组对边分别平行这个特点，找一找对应的高。"
    if k == "count" and re.search("选|搭配|一套|套餐", t):
        return f"想想你答对的{ref}，不同搭配可以分步数。现在也可以分步选，但要留意每次选择后还剩哪些可能。"
    if k == "division" and "商" in t:
        return f"你在{ref}这道除法题上答对了。那道题出现了商，这次也可以把几个量放进同一个等式里。"
    if k == "ratio" and "倍" in t:
        return f"还记得你答对的{ref}吗？那道题也有“倍”字。两题都可以画一画线段，找出哪一段是1份。"
    if k == "surplus" and old:
        return f"你做对过{ref}，那里的“{old}”是个很有用的线索。这次也要分清每种分法下东西够不够。"
    return (
        f"还记得你答对的{ref}吗？这两题都和{name}有关。咱们把旧题里的关系用到这一步。"
    )


def moves(k, q):
    _, _, _, idea, act, ask = ACTIONS[k]
    if k == "age" and "倍" not in q:
        ask = "哪两处说的是相同的年龄？把它们连起来，再标一标同一年两人的年龄差。"
    if k == "error":
        m = re.search(
            r"(被减数|减数|加数|一个数)(?:的)?(?:末尾|后面|最后)(?:又)?多写了?(?:一个|1个)?0",
            q,
        )
        if m:
            noun = m[1]
            idea = f"把原来的{noun}画成一格。末尾多写一个0，它就变成了同样大小的10格。"
            act = "在两行算式里，把没写错的那个数上下对齐。比较结果时，这个不变的部分就抵消了。"
            ask = "10格里原来就有1格。两个结果相差的那部分，相当于原来的几格？"
        elif "十位" in q:
            idea = "数字站的位置很重要。个位上的数字变1，整个数就变1；十位上的数字变1，整个数就变10。"
            act = "画一张数位表，把正确和看错的数字分两行写。每一列都标出多了多少或少了多少。"
            ask = "先看十位，这一列的变化让整个数增加或减少了几个十？"
    if k == "division":
        m = re.search(r"(\d+)除以某数[，,]商(?:是|为)?(\d+)余(?:数是|数为)?(\d+)", q)
        if m:
            a, b, c = m.groups()
            act = f"把未知的除数画成一个方框，把题里的数放回去：{a}＝□×{b}＋{c}。"
            ask = f"想单独留下□×{b}，等式两边应该先减去几？"
        elif "四数之和" in q:
            act = "总和里包含四个数。先从总和中划掉已经知道的商和余数，画出剩下两个数的线段图。"
            ask = "剩下的是哪两个数的和？其中较长的那条线能分出几段除数，还多出多少？"
        elif "余数可能" in q:
            act = "从0开始，按顺序写下比除数小的非负整数，再逐个对照选项。"
            ask = "假如余数和除数一样大，是不是还可以再分出一组？"
    if k == "parallelogram":
        if "面积" in q or re.search(r"[A-Z]{2}\s*=", q):
            idea = (
                "同一个平行四边形，换一条边当底，面积不会变。两组对应的底×高应当相等。"
            )
            act = "先用图中的直角标记给底和高配对，把两组分别写在等号两边。没给出的长度先画个方框。"
            ask = "哪一组的底和高都已知？你能先用它们写出面积算式吗？"
        else:
            ask = "用三角尺的直角去比一比，哪条线既垂直于底所在的直线，又连到了对边？"
    if k == "count" and "排" in q:
        idea = "排队时，每个位置只能站一个人，已经站好的人不能再选一次。"
        act = "画一排空格，从左到右给每个位置标上可选的人数。先试着让一个人站在最左边。"
        ask = "第一个位置确定后，第二个位置还可以选几个人？再往后，选择数会怎么变？"
    if k == "ratio":
        m = re.search(r"的(\d+)倍", q)
        if m:
            idea = f"“谁是另一方的{m[1]}倍”这句话里，把被比较的量画成1份，{m[1]}倍就画同样长的{m[1]}份。"
            if re.search("倍[多少]", q):
                act = "先画整份，再把多出或少掉的那一小段单独标出来，别把它也当成完整的一份。"
                ask = "如果要让图上只剩整份，你得先给总数补上一段，还是减去一段？"
            elif re.search("共有|原有.*共", q):
                act = "画两行记录，第一行写原来的总数，第二行把增加的添进去，把离开的减掉。"
                ask = "倍数关系成立时，两边一共对应几份？你应该用哪一行的总数来分？"
            elif "相同" in q:
                act = (
                    "先画两条一样长的线，一条减去转出的那一段，另一条加上同样长的一段。"
                )
                ask = (
                    "转完后两条线相差几个转出的小段？对照倍数关系，这个差又相当于几份？"
                )
    if k == "path":
        if re.search("无法通行|不能通行|封闭|绕开|避开|不.{0,4}经过|禁止经过", q):
            act = "把不能走的点和路段划去，给其余的路画上符合题意的方向。先在起点写1。"
        elif re.search("必须经过|经由|经过.{1,12}再到|先去", q):
            act = "把必经的地方圈出来，行程就分成前后两段。先在起点标1，数到圈出的地方为止。"
            ask = "前半程每一种走法都能接哪些后半程的走法？两段的走法数该怎么组合？"
    if k == "surplus":
        m = re.findall(r"(?:分|发|放)(\d+)(?:个|本|块|朵|颗|只)", q)
        if len(m) == 2 and m[0] != m[1]:
            act = f"表格的两行分别写每份{m[0]}和每份{m[1]}，旁边标注各自的余缺。注意两次分的总数和份数都没变。"
            ask = "每份相差多少？全部份数造成的差，又可以用哪两个余缺数算出来？"
    return idea, act, ask


def compose(k, r, head, strategy):
    intro = bridge(k, r)
    topic = "物品转移" if k == "transfer" else ACTIONS[k][2]
    idea, act, ask = moves(k, stem(head))
    if strategy == "Stepwise Scaffolding":
        return f"{intro}\n\n第一步，{idea}\n第二步，{act}\n\n{ask}"
    if strategy == "Retrieval Practice":
        return f"{intro}\n\n先别看提示，试着说一说，关于{topic}，你还记得哪些规律？\n\n想好后再核对：{idea}{act}\n{ask}"
    if strategy == "Conceptual Explanation":
        return f"{intro}\n\n关键在这里：{idea}\n\n{act}{ask}"
    assert strategy == "Analogical Transfer"
    return (
        f"{intro}\n\n先把两道题里不变的关系找出来。{idea}\n换到这道题，{act}\n\n{ask}"
    )


def policy(public, base, model):
    head, card, strategy = task(public)
    assert all(stamp(r) < stamp(head) for r in card)
    k, source, p = predict(head, model)
    trace = {"action": k, "source": source, "p": p, "strategy": strategy}
    if norm(head) in {norm(x["record"]) for x in model["examples"]}:
        return base, dict(trace, reason="same_stem")
    if not k or p < model["gate"] or not supported(k, head):
        return base, dict(trace, reason="no_action")
    valid = [
        r
        for r in card
        if qid(r) != qid(head) and r.endswith("结果: 正确") and supported(k, r)
    ]
    if not valid:
        return base, dict(trace, reason="no_link")
    # Keep the draft's historical choice whenever its topic and outcome are supported.
    refs = BRACKET.findall(base)

    def key(r):
        index = refs.index(qid(r)) if qid(r) in refs else len(refs)
        return (
            qid(r) in refs,
            len(set(features(r)) & set(features(head))),
            stamp(r),
            -index,
            r,
        )

    r = max(valid, key=key)
    answer = compose(k, r, head, strategy)
    flags = inspect(public, answer, 0)
    assert flags["has_good"] and not flags["wrong"] and not flags["off"]
    return answer, dict(trace, reason="transfer", link=qid(r), retained=qid(r) in refs)


def run(src, modelpath, out):
    assert __debug__
    out.mkdir()
    model = load(modelpath)
    assert model["actions"] == sha(Path(__file__).with_name("actions.py")) and model[
        "metric"
    ] == sha(Path(__file__).with_name("metric.py"))
    answers = []
    for r in read(src):
        assert set(r) <= {"id", "public", "base"}
        text, trace = policy(r["public"], r["base"], model)
        answers.append({"id": r.get("id"), "content": text, "trace": trace})
    write(out / "responses.jsonl", answers)
    lock = {
        "model": sha(modelpath),
        "input": sha(src),
        "output": sha(out / "responses.jsonl"),
        "policy": sha(Path(__file__)),
        "n": len(answers),
        "changed": sum(x["trace"]["reason"] == "transfer" for x in answers),
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2), "utf8")
    print(lock)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
