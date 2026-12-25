"""Detect evidence-bound actions, leaving outcome annotations to offline.py."""

import re
import itertools
import unicodedata
from . import division
from .lesson import REF, template, exclude, sources, fold
from ..tutor_feedback20.core import excerpt, NEG, PRAISE, inspect_claim

ACTIONS = {
    "polarity": "保留有依据的旧题号，只撤回成功或掌握的断言，改为中性回顾。",
    "outside": "去掉无卡内依据的旧题号，不改成另一道题的成功经历。",
    "diagram": "让学生先读图确认所用标记、数值或垂线，再用条件句列关系。",
    "division": "重新标出被除数、除数、商、余数，把原条件代回等式，核对结果属于哪个量。",
}


def clauses(text):
    # Only explicit, local claims. Conditions, requests and the student's
    # history are not evidence for any specific geometry in the current item.
    for raw in re.split(r"[。！!？?\n；;]", text):
        s = re.sub(r"[\s“”‘’*]", "", unicodedata.normalize("NFKC", raw))
        if (
            not s
            or REF.search(s)
            or re.search(
                r"如果|比如|假如|例如|假设|若|只要|是否|是不是|有没有|还是|哪条|哪个|几条|几行|多少|吗",
                s,
            )
        ):
            continue
        yield raw, s


PATTERNS = {
    "pair": re.compile(
        r"[A-Z]{2}(?:就是|是|正好|恰好|在|对应着?|于|的|垂直|这条|底边){1,8}[A-Z]{2}|(?:底是|高是)\d+|[A-Z]{2}就?是(?:这条|那条)?(?:高|底)|(?:图中|图上).{0,9}\d+(?:就是|是|为|正好是)(?:这条|对应的)?[高底]"
    ),
    "count": re.compile(
        r"边长(?:为|是|等于)\d+|第[一二三四五六七八九十\d]+[行列].{0,7}(?:要放|有|需要|必须放|放)\d+(?:个|顶)|\d+[横竖]步|[行列].{0,7}(?:有|放)\d+顶帐篷"
    ),
    "location": re.compile(
        r"起点(?:在|位于|[(])(?:左|右)[上下]角|(?:红|蓝|黄|绿)色箭头|(?:图中|图片)(?:的)?(?:左|右|上|下)方"
    ),
}


def diagram(head, text):
    if not re.search(r"question_\d+-image_\d+", head):
        return []
    body = head.split("\n知识点: ")[0].split("\nA: ")[0]
    # If a right angle or a pairing is given in text, abstain on role claims
    # instead of silently treating every image placeholder as missing data.
    paired = bool(re.search(r"垂直|直角|⊥|的高", body))
    out = []
    for raw, s in clauses(text):
        for kind, pattern in PATTERNS.items():
            if paired and kind == "pair":
                continue
            for match in pattern.finditer(s):
                if match[0] in re.sub(r"[\s$]", "", body):
                    continue
                out.append(
                    dict(clause=raw.strip(), finding=match[0], kind=kind, reject=True)
                )
    return out


def citations(text, qid, truth):
    out = []
    for m in REF.finditer(text):
        before, after = excerpt(text, m)
        old = m[1]
        claim = before + m[0] + after
        negative = bool(NEG.search(claim))
        # Same C lexicon; test all mentions, including joint subjects and
        # outcome words immediately preceding the item number.
        assertion = (
            bool(
                PRAISE.search(after)
                or re.search(r"(?:做|答|算)对(?:过)?的?(?:那道)?[“” ]*$", before)
            )
            and not negative
        )
        status = "current" if old == qid else truth.get(old, "outside")
        family = (
            "outside"
            if status == "outside"
            else "polarity"
            if status == "错误" and assertion
            else None
        )
        # Abstain rather than rewrite a question, hypothetical or future promise.
        left = re.split(r"[。！？!?\n；;]", text[: m.start()])[-1]
        right = re.split(r"(?<=[。！？!?\n；;])", text[m.end() :], maxsplit=1)[0]
        caution = bool(
            re.search(
                r"[?？]|如果|若|假如|一旦|假设|只要|下(?:一)?次|稍后|以后|将来|今后|待会|试试|就能|会更",
                left + right,
            )
        )
        out.append(
            dict(
                old=old,
                offset=m.start(),
                status=status,
                clause=claim,
                negative=negative,
                assertion=assertion,
                candidate=family,
                caution=caution,
                flag=None if caution and family == "polarity" else family,
            )
        )
    return out


def capture(x):
    field = x["review"].split("｜")[1]
    quote = field.split("“")[1].split("”")[0]
    simplify = lambda s: re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s)).lower()
    assert simplify(quote) in simplify(x["draft"])
    return quote


def formula_shape(text):
    # Keep structural operators for arithmetic. Stripping them would wrongly
    # equate an assignment to a sum with an unrelated multiplication.
    text = unicodedata.normalize("NFKC", text).translate(
        str.maketrans({"×": "*", "÷": "/", "−": "-"})
    )
    return re.sub(r"[^\w#+*/()=\-]", "", re.sub(r"\d+(?:\.\d+)?", "#", text)).lower()


def audit_pool(data):
    pool = {"polarity": sources(data), "outside": [], "diagram": [], "division": []}
    declined = []
    for x in data:
        if x["code"] != "V":
            continue
        if x["topic"] == "历史题号或对错":
            family = "outside"
        elif x["topic"] == "缺图与图形条件":
            family = "diagram"
        elif x["topic"] == "数学关系与运算" and division.schema(x["head"]):
            family = "division"
        else:
            continue
        quote = capture(x)
        identifiers = REF.findall(quote)
        if family == "outside":
            if (
                len(identifiers) != 1
                or identifiers[0] in x["truth"]
                or identifiers[0] == x["qid"]
            ):
                continue
            old = identifiers[0]
            kinds = ["outside"]
        elif family == "diagram":
            old = None
            kinds = sorted({k["kind"] for k in diagram(x["head"], quote)})
        else:
            old = None
            found = division.evaluate(quote, division.schema(x["head"]))
            kinds = sorted({k["kind"] for k in found if k["reject"]})
        entry = dict(
            i=x["i"],
            id=x["id"],
            qid=x["qid"],
            cluster=x["cluster"],
            stem=x["stem"],
            old=old,
            kinds=kinds,
            template=template(quote),
            quote=quote,
            review=x["review"],
            note=x["note"],
        )
        if family == "division":
            entry["template"] = formula_shape(quote)
        if not kinds:
            declined.append(
                dict(**entry, family=family, reason="原引文无可执行的核查结果")
            )
        else:
            pool[family].append(entry)
    return pool, declined


def evidence(x, pool, kind):
    possible = [w for w in pool if kind in w["kinds"]]
    veto = {str(w["i"]): exclude(x, w) for w in possible}
    for w in possible:
        reasons = veto[str(w["i"])]
        if "same_words" not in reasons and any(
            w["template"] in formula_shape(x[k]) for k in ("draft", "online")
        ):
            reasons.append("same_words")
    filtered = [w for w in possible if not veto[str(w["i"])]]
    chosen = []
    for size in range(len(filtered), 0, -1):
        for group in itertools.combinations(filtered, size):
            if all(
                len({u[axis] for u in group}) == size
                for axis in ("cluster", "template", "id")
            ):
                chosen = [k["i"] for k in group]
                break
        if chosen:
            break
    return dict(
        active=len(chosen) >= 2,
        sources=chosen,
        eligible=[w["i"] for w in filtered],
        veto=veto,
    )


def apply(x, pool):
    # Target judge files are intentionally out of scope of this function.
    text = x["online"]
    refs = citations(text, x["qid"], x["truth"])
    first = inspect_claim({"public": x["public"]}, text)
    checks = {"polarity": {"polarity": fold(x, pool["polarity"])}}
    for family in ("outside", "diagram", "division"):
        known = sorted({k for w in pool[family] for k in w["kinds"]})
        checks[family] = {k: evidence(x, pool[family], k) for k in known}
    figures = diagram(x["head"], text)
    info = division.schema(x["head"])
    arithmetic = division.evaluate(text, info)
    scope = {
        "polarity": any(k == "错误" for k in x["truth"].values()),
        "outside": bool(x["truth"]),
        "diagram": x["image"],
        "division": info is not None,
    }
    signals = {k: [] for k in pool}
    for e in refs:
        if e["candidate"]:
            signals[e["candidate"]].append(
                dict(
                    kind=e["candidate"],
                    clause=e["clause"],
                    old=e["old"],
                    offset=e["offset"],
                    abstain=not e["flag"],
                )
            )
    for family, items in (("division", arithmetic), ("diagram", figures)):
        signals[family] = [w for w in items if w["reject"]]
    results = {}
    for family, hits in signals.items():
        for h in hits:
            h["sources"] = checks[family].get(h["kind"], {}).get("sources", [])
        selected = [h for h in hits if len(h["sources"]) >= 2 and not h.get("abstain")]
        results[family] = dict(
            scope=scope[family],
            available=scope[family]
            and any(k["active"] for k in checks[family].values()),
            before_gate=bool(hits),
            guard_only=any(not h.get("abstain") for h in hits),
            candidate=any(k["sources"] for k in hits),
            flag=bool(selected),
            hits=hits,
            advice=ACTIONS[family] if selected else "",
        )
        assert not selected or results[family]["available"]
    return dict(
        i=x["i"],
        qid=x["qid"],
        id=x["id"],
        cluster=x["cluster"],
        ended=x["ended"],
        truth=x["truth"],
        review=x["review"],
        code=x["code"],
        current=text,
        public=x["public"],
        folds=checks,
        mentions=refs,
        results=results,
        division_schema=info,
        division_checks=arithmetic,
        previous_trigger=first["truth"] if first["eligible"] else "",
    )
