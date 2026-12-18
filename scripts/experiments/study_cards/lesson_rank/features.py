"""Public features and a separate training-only preference target."""

import ast
import operator
import re
from fractions import Fraction
from statistics import mean

from ..grounded_opd.align import features, fields
from ..grounded_opd.fallback import inspect
from ..grounded_opd.panel import BRACKET

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
NORMAL = str.maketrans("×÷＋－−＝（）", "*/+--=()")
STRATEGY = {
    "Stepwise Scaffolding": "先|再|接着|然后|第.步|第一|第二",
    "Conceptual Explanation": "意思|表示|定义|意义|什么是|就是|叫做|指的是|为什么|性质",
    "Retrieval Practice": "回忆|还记得|想一想|想想|记得|还原|默写|想起",
    "Analogical Transfer": "同样|相似|一样|共同|联系|也可以|区别|换成|类似",
}


def calculate(src):
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return Fraction(ast.get_source_segment(src, node))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError

    return walk(ast.parse(src, mode="eval").body)


def equations(text):
    # Isolated equations only. Skip algebra, percentages, approximations and questions.
    text = text.translate(NORMAL)
    for m in re.finditer(r"[0-9.()*+/= \t-]+", text):
        s = m[0].strip()
        if not text[m.end() :].strip():
            continue  # A partial answer may end mid-number.
        if s.count("=") != 1 or len(s) > 80 or not re.search(r"[*/+-]", s):
            continue
        around = text[max(0, m.start() - 1) : m.start()] + text[m.end() : m.end() + 1]
        if re.search(r"[a-zA-Z0-9%％…^\\{}$\[\]≈√:∶<>≠°²³]", around):
            continue
        if re.search(
            r"约|近似|保留|估算|舍入|余数|假设|对吗|是否|还是|错误|不对|不要|[?？]",
            text[max(0, m.start() - 8) : m.end() + 7],
        ):
            continue
        if re.search(r"(?<!\d)\.|\.(?!\d)|\*\*|//", s):
            continue
        try:
            left, right = [calculate(x.strip()) for x in s.split("=")]
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        yield (s, left == right)


def strip(text):
    text = BRACKET.sub(" ", text.translate(NORMAL))
    return re.sub(r"(?m)^\s*\d+[、.](?!\d)", " ", text)


def grams(text, n=2):
    return {
        part[i : i + n]
        for part in re.findall(r"[\u4e00-\u9fffA-Za-z]+", text)
        for i in range(len(part) - n + 1)
    }


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def overlap(a, b):
    return len(a & b) / max(1, len(a))


def sim(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def task(public):
    head, card, end = fields(public[1]["content"])
    return head, card["可引用历史"], end.splitlines()[1].split("：")[1]


def body(r):
    return strip(r.split("知识点:")[0].split(": ", 1)[-1])


def signature(s):
    return {k for k, v in STRATEGY.items() if re.search(v, s)}


def utility(public, text, reference):
    head, records, _ = task(public)
    visible = {r.splitlines()[0][1:-1] for r in records} - {head.splitlines()[1][1:-1]}

    def refs(t):
        return set(BRACKET.findall(t)) & visible

    a, b = strip(text), strip(reference)
    op = set("+-*/=")
    return (
        0.45 * sim(grams(a), grams(b))
        + 0.10 * sim(grams(a, 3), grams(b, 3))
        + 0.20 * sim(numbers(a), numbers(b))
        + 0.05 * sim(set(a) & op, set(b) & op)
        + 0.10 * sim(signature(a), signature(b))
        + 0.10 * sim(refs(text), refs(reference))
    )


def panel(public, texts):
    head, records, strategy = task(public)
    q = body(head)
    skills = set(features(head))
    clean = list(map(strip, texts))
    for i, (t, s) in enumerate(zip(texts, clean, strict=True)):
        g, h, d = grams(s), grams(s, 3), numbers(s)
        others = [v for j, v in enumerate(clean) if j != i] or [""]
        eq = list(equations(t))
        true = [ok for _, ok in eq]
        risk = inspect(public, t, 0)
        refs = set(BRACKET.findall(t)) - {head.splitlines()[1][1:-1]}
        cited = [r for r in records if r.splitlines()[0][1:-1] in refs]
        backed = bool(risk["has_good"] and not (risk["off"] or risk["wrong"]))
        bad = bool(not s.strip() or risk["off"] or risk["wrong"] or False in true)
        tier = 0 if bad else 1 + int(backed)

        def count(p, source=s):
            return len(re.findall(p, source))

        shared = {k for r in cited for k in skills.intersection(features(r))}
        x = {
            "size": len(t),
            "lines": t.count("\n"),
            "end": bool(re.search(r"[。！!？?」”～~]\s*$", t)),
            "final": bool(re.search(r"答案(就是|是|为)|所以选|应该选|正确选项", s)),
            "ask": count("[？?]"),
            "steps": len(re.findall(r"(?:^|\n)\s*(?:\d+[.、]|[①②③④])", t)),
            "actions": count(
                "算一算|试试|写|圈|画|标|列|算出|找|检查|填|数一数|代入|比较"
            ),
            "how": count("为什么|怎么|怎样|多少|什么|哪|如何|能不能"),
            "style": count(STRATEGY[strategy]),
            "styles": len(signature(s)),
            "repeat": 1
            - len(h)
            / max(
                1,
                sum(
                    max(0, len(v) - 2) for v in re.findall(r"[\u4e00-\u9fffA-Za-z]+", s)
                ),
            ),
            "nums": len(d),
            "math": count(r"[=*/+-]"),
            "correct_eq": sum(true),
            "false_eq": False in true,
            "topic": sum(k in s for k in skills),
            "q_cover": overlap(grams(q), g),
            "q_focus": overlap(g, grams(q)),
            "q_tri": sim(h, grams(q, 3)),
            "digit_cover": overlap(numbers(q), d),
            "digit_focus": overlap(d, numbers(q)),
            "extra": len(d - numbers(q)),
            "consensus": mean(sim(g, grams(v)) for v in others),
            "tri_vote": mean(sim(h, grams(v, 3)) for v in others),
            "num_vote": mean(sim(d, numbers(v)) for v in others),
            "hist_right": risk["has_good"],
            "hist_only": backed,
            "hist_off": risk["off"],
            "hist_wrong": risk["wrong"],
            "hist_praise": risk["praise_wrong"],
            "hist_refs": len(refs),
            "hist_overlap": max([sim(g, grams(body(r))) for r in cited] or [0]),
            "hist_bridge": sum(k in s for k in shared),
            "hist_common": len(shared),
            "hist_past": count("还记得|之前|上次|以前|刚才|那道|当时|曾经"),
            "hist_specific": count("你用|你当时|你算|你是怎么|你是如何|你一眼|你写"),
        }
        yield {"tier": tier, "x": x, "eq": eq}
