"""Extract role-bound operations; keep manually written extra checks separate."""

import re
from collections import defaultdict
from itertools import product
from .features import clean
from .extract import ops, key

NOUN = re.compile(
    r"(被除数|除数|余数|余|商|被减数|减数|加数|差|和|积|年龄|速度|底角|顶角|长|宽|高|总数|一共|共有|共|剩下|余下|给|增加|减少|多|少)(?:为|是|有|了|等于|比|多|少){0,2}$"
)


def roles(stem, pos=False):
    s = clean(stem)
    result = defaultdict(set)
    for j, m in enumerate(re.finditer(r"\d+", s)):
        a = NOUN.search(s[: m.start()])
        name = "pos" + str(j)
        if not pos and a:
            name = {"余": "余数", "共": "共有", "一共": "共有"}.get(a[1], a[1])
        result[int(m[0])].add(name)
    for k in (0, 1, 2, 10, 60, 100, 180):
        if k not in result:
            result[k].add("literal" + str(k))
    return {k: list(v)[0] for k, v in result.items() if len(v) == 1}


def signature(a, op, b, bind):
    if a not in bind or b not in bind:
        return None
    p, r = bind[a], bind[b]
    if op in ("+", "*"):
        p, r = sorted((p, r))
    return "|".join([p, op, r])


def possible(bind, entries):
    return [
        s
        for s in entries
        if any(signature(a, k, b, bind) == s for a, b, k in product(bind, bind, "+-*/"))
    ]


def extended(body):
    for op in ops(body):
        yield dict(op, form="numeric")
    rules = [
        (
            r"(\d+)(?:里面|中|里)(?:包含|有|有多少|能装下){1,2}(?:了)?(?:多少|几)个(\d+)",
            "/",
        ),
        (r"(\d+)(?:是|比)(\d+)(?:的|大了|大|多了)?(?:几|多少)倍", "/"),
        (r"用(\d+)去?(?:乘以?|乘上)(\d+)", "*"),
    ]
    z = re.sub(r"[ \t$]", "", body)
    for pattern, k in rules:
        for m in re.finditer(pattern, z):
            a, b = map(int, m.groups())
            yield dict(a=a, b=b, op=k, key=key(a, k, b), literal=m[0], form="verbal")


def manual(stem, body):
    # These are hand specified, not learned. Require specific public semantic conditions.
    txt = re.sub(r"[\s$“”*]", "", body)
    findings = []

    def scan(tag, pattern):
        if m := re.search(pattern, txt):
            findings.append([tag, m[0]])

    if m := re.search(
        r"(\d+)除以某数[，,]商(?:是|为)?(\d+)余(?:数)?(?:是|为)?(\d+)", stem
    ):
        n, q, r = map(int, m.groups())
        if q > 0 and n > r and (n - r) % q == 0 and (n - r) // q > r:
            scan("商自乘", rf"(?<!\d){q}(?:乘以?|×){q}(?!\d)")
            scan(
                "把余数当除数",
                rf"{n}(?:减去?|[-−])(?:这个|那个|刚才的|算出的)?(?:结果|积|乘积).{{0,24}}(?:那个数|除数|某数)",
            )
            scan(
                "先算未知乘积",
                rf"(?:先|试着|试试).{{0,8}}算.{{0,5}}{q}(?:乘以?|×)[(（]?(?:那个数|未知数|某数|除数).{{0,7}}(?:是多少|等于多少|算出来)",
            )
    d = re.findall(r"差(?:是|为)(\d+)", stem)
    if (
        len(d) == 2
        and re.search(r"(?:被减数|减数).{0,12}0", stem)
        and re.search("漏|多写", stem)
    ):
        x, y = sorted(map(int, d))
        if (y - x) % 9 == 0 and x > 0 and 10 * x != y:
            scan("相除求倍数", rf"{y}(?:除以|÷|/|里.{{0,10}}个|是|比){x}(?!\d)")
            scan(
                "差也变十倍",
                r"(?:现在的差|错误的差|新差|差也|算出的差|差就|结果也).{0,18}(?:原来|正确|扩大|变成).{0,10}10倍",
            )
            scan(
                "差额除错量",
                rf"(?:{y}[-−]{x}|{y - x}).{{0,44}}(?:用它|这个数|差值|□|这个结果|再|然后|它)(?:去)?(?:除以|÷){x}(?!\d)",
            )
            scan("错误倍数解释", r"10倍(?:减去|减|[-−])(?:原来的)?9倍")
    return findings


def classify(card, stem, body):
    binds = {k: roles(stem, k == "pos") for k in ["pos", "role"]}
    result = defaultdict(list)
    found = list(extended(body))
    for m in found:
        if m["key"] in card["literal"]:
            result["literal"].append(m["literal"])
        for tag, bind in binds.items():
            sig = signature(m["a"], m["op"], m["b"], bind)
            if sig and sig in card[tag]:
                if m["form"] == "numeric":
                    result[tag].append([sig, m["literal"]])
                if tag == "role":
                    result["verbal"].append([sig, m["literal"]])
    result["extra"] = manual(stem, body)
    result["total"] = result["extra"] + result.get("verbal", [])
    return dict(result)
