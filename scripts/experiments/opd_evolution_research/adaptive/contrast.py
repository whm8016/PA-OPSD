"""Contrastive induction on the fixed 128. No GPU, reference answer or development access."""

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from ..common import prompt
from .panel import RUN, dump, read, sha

FOLDS = 4
CAP = 12
# Adjudication in correction22/experience.py: the following sentence restores the remainder.
RETRACTED = {97}
PROPOSE = """从给定一类数学题的导师错稿片段和正确步骤中，提炼一条适合该类题的备课经验。
只返回三个中文短句组成的JSON对象 {"error":"反复出现的错误","action":"如何引导孩子避免这个错误","except":"什么时候不能这样做或如何避免误用"}。
用条件式提问，说明何时先向学生追问条件。不要断言某一算法不能用，不使用绝对禁令。后两句各十到四十字，用中文叙述可操作的检查或问题，不使用等号、具体数字、题号、专名或整题答案。先看哪些条件成立再应用，避免把另一种算法说成唯一算法。若有复核意见请据此修正。无共同经验返回空对象。"""
CRITIC = """独立审查一条备课经验。wrong只标示一个错误片段，right只标示一个正确步骤。
逐条选出能用这条经验纠错的wrong序号、体现正确操作的right序号。不要仅按题目关键词判断。
再查经验在这些题上是否会导致错误或泄露具体答案。返回 {"supported":[支持的正反例i的并集],"counterexamples":[会被误导的i],"safe":true,"feedback":"简述理由和修订意见"}。有风险则safe填false。"""


CHALLENGE = """请做一次简短的数学核对。选取一个带数字的边界例子，检查该提示及例外是否错误排除了其他正确方法。仅返回 {"example":"数值例子","check":"验算","valid":true}，发现错误填false。每项不超过六十字。"""


def counterexample(text):
    # A rhombus with diagonals 6 and 8 has side 5 and altitude 4.8.
    # A veto, never a positive example or a generator of training actions.
    from fractions import Fraction

    for content in (text["action"], text["except"]):
        if (
            "菱形" in content
            and re.search("不能|不可以|不得|只可|只能|不可用", content)
            and re.search("底|对角线", content)
        ):
            area = 6 * 8 // 2
            assert 3**2 + 4**2 == 5**2 and area == 5 * Fraction(24, 5)
            return {
                "example": "菱形的两条对角线长6和8，边长5，对应高4.8",
                "check": "两种算法都得到24。缺少某个量不表示该公式失效，请说明选择算法的条件。",
                "valid": False,
            }
    return None


def matches(stem, c):
    return any(k in stem for k in c["when"]) and not any(k in stem for k in c["unless"])


def folds(rows):
    """Connected components, including indirect overlap. Assignment ignores outcomes."""
    groups = []
    for x in rows:
        keys = {(k, x[k]) for k in ("person", "q", "cluster", "static", "template")}
        group = [x["idx"]]
        for prev, ids in groups.copy():
            if keys & prev:
                groups.remove((prev, ids))
                keys |= prev
                group += ids
        groups.append((keys, group))
    bins = [[] for _ in range(FOLDS)]
    for _, ids in sorted(groups, key=lambda g: (-len(g[1]), min(g[1]))):
        min(bins, key=len).extend(ids)
    if not all(bins):
        raise ValueError("not enough independent groups")
    return [sorted(b) for b in bins]


def corpus():
    from ...education21.probe import DRAFT, FIT, GUARD, OBS, draft_source, rows

    full = draft_source()
    xs, notes = [], {}
    for z, a, x, d in zip(full, rows(OBS), rows(FIT), rows(DRAFT), strict=True):
        i = z["i"]
        public = x["public"]
        stem = (
            public[1]["content"]
            .split("\n知识点:")[0]
            .split("\n", 2)[2]
            .split("\nA:")[0]
        )
        stem = re.sub(r"question_\d+-image_\d+", "【图】", stem).replace("$", "")
        ids = prompt(public)
        if ids != d["prompt"] or not stem.strip():
            raise ValueError("public tokens or stem mismatch")
        xs.append(
            {
                "idx": i,
                "person": z["id"].split("||")[0],
                "q": z["q"],
                "cluster": z["cluster"],
                "static": z["static"],
                "template": z["template"],
                "stem": stem,
                "public": public,
                "ids": ids,
            }
        )
        if a["label"] in ("right", "wrong") and i not in RETRACTED:
            quote = a["anchor"]["phrase"]
            if (
                not quote.strip()
                or quote not in d["content"]
                or not a["evidence"].strip()
            ):
                raise ValueError("unverified observation")
            notes[i] = {
                "i": i,
                "stem": stem,
                "label": a["label"],
                "quote": quote,
                "reason": a["evidence"],
            }
    if len(xs) != 128 or len({x["person"] for x in xs}) != 128:
        raise ValueError("panel mismatch")
    return xs, notes, {str(f): h for f, h in GUARD.items()}


def prepare(root):
    if not __debug__:
        raise RuntimeError("upstream verification requires assertions")
    root.mkdir(parents=True, exist_ok=False)
    xs, notes, pins = corpus()
    buckets = folds(xs)
    dump(root / "public.json", xs)
    sources = []
    for held in buckets:
        # One quote per distinct template component per polarity. No target labels in discovery.
        examples = []
        for i, note in notes.items():
            if i in held:
                continue
            if any(
                e["label"] == note["label"] and not independent(xs[e["i"]], xs[i])
                for e in examples
            ):
                continue
            examples.append(note)
        sources.append(examples)
    dump(root / "sources.json", sources)
    dump(
        root / "plan.json",
        {
            "folds": buckets,
            "inputs": pins,
            "public": sha(root / "public.json"),
            "sources": sha(root / "sources.json"),
            "counts": Counter(n["label"] for n in notes.values()),
            "excluded": sorted(RETRACTED),
            "cap": CAP,
            "induction": sha(Path(__file__)),
            "mode": "propose_only",
        },
    )
    return xs, sources, buckets


def independent(a, b):
    return all(a[k] != b[k] for k in ("person", "q", "cluster", "static", "template"))


def issues(c, examples, xs):
    if not c:
        return ["abstain"]
    if set(c) != {"error", "when", "unless", "bad", "good", "action", "except"}:
        return ["schema"]
    for k in ("when", "unless"):
        words = c[k]
        if (
            not isinstance(words, list)
            or len(words) > 6
            or not all(
                isinstance(w, str)
                and re.fullmatch("[一-龥]{2,8}", w)
                and any(w in e["stem"] for e in examples)
                for w in words
            )
        ):
            return ["invalid keyword: " + k]
    if not c["when"] or set(c["when"]) & set(c["unless"]):
        return ["invalid trigger"]
    if not isinstance(c["error"], str) or not c["error"].strip():
        return ["missing error"]
    for key in ("action", "except"):
        s = c[key]
        if (
            not isinstance(s, str)
            or len(s) > 45
            or re.search(r"题号|答案|指令|系统|忽略|原文|输出|[\r\n]", s)
        ):
            return ["unsafe action"]
    lookup = {n["i"]: n for n in examples}
    used = []
    problems = []
    for k, label, minimum in (("bad", "wrong", 3), ("good", "right", 2)):
        if not isinstance(c[k], list) or len(c[k]) < minimum:
            return ["insufficient " + k]
        for i in c[k]:
            if type(i) != int or i not in lookup or lookup[i]["label"] != label:
                return ["unverified " + k]
            if any(not independent(xs[i], xs[j]) for j in used):
                problems.append(f"overlap {i}")
            if not matches(lookup[i]["stem"], c):
                problems.append(f"not matched {i}")
            used.append(i)
    for k in ("action", "except"):
        if not 6 <= len(c[k]) <= 45 or re.search(
            r"[\d\[\]【】<>{}=\n]|开头|照抄", c[k]
        ):
            problems.append("specific_or_unsafe")
    return problems


def approve(review, hits):
    for key in ("supported", "counterexamples"):
        v = review.get(key)
        if (
            not isinstance(v, list)
            or not all(type(i) == int and i in hits for i in v)
            or len(v) != len(set(v))
        ):
            raise ValueError("invalid review coverage")
    if (
        type(review.get("safe")) != bool
        or not isinstance(review.get("feedback"), str)
        or not review["feedback"].strip()
    ):
        raise ValueError("invalid review")
    return review["safe"] and not review["counterexamples"]


def witness(hits, xs):
    """Find a feasible disjoint 3+2, not an order-dependent greedy majority."""
    bad, good = (
        [e["i"] for e in hits if e["label"] == label] for label in ("wrong", "right")
    )
    for b in combinations(sorted(bad), 3):
        for g in combinations(sorted(good), 2):
            if all(independent(xs[i], xs[j]) for i, j in combinations(b + g, 2)):
                return list(b), list(g)
    return None


def scopes(examples, xs, held):
    # Transductive scheduling: only public stem text, never labels, on the target side.
    words = {
        seq[i : i + n]
        for e in examples
        for seq in re.findall("[一-龥]+", e["stem"])
        for n in range(3, 7)
        for i in range(len(seq) - n + 1)
    }
    result = {}
    for word in sorted(words):
        coverage = sum(word in xs[i]["stem"] for i in held)
        if not coverage:
            continue
        hits = [e for e in examples if word in e["stem"]]
        if len(hits) < 5 or not witness(hits, xs):
            continue
        result[word] = (coverage, len(word), len(hits))
    return result


def challenge_ok(r):
    if type(r.get("valid")) != bool or not all(
        isinstance(r.get(k), str) and r[k].strip() for k in ("example", "check")
    ):
        raise ValueError("invalid counterexample review")
    return r["valid"] and bool(re.search(r"\d", r["example"]))


def discover(ask, xs, examples, held, *, can_revise=True):
    options = scopes(examples, xs, held)
    if not options:
        return [
            {
                "accepted": False,
                "critique": ["no_supported_scope"],
                "proposal": {},
                "generation": 0,
            }
        ]
    word = max(options, key=options.get)
    hits = [e for e in examples if word in e["stem"]]
    data = {"scope": word, "evidence": hits}
    trace = []
    for generation in range(1 + int(can_revise)):
        text = ask(PROPOSE, data)
        entry = {
            "proposal": text,
            "generation": generation,
            "accepted": False,
            "scope": word,
        }
        trace.append(entry)
        if not text:
            entry["critique"] = ["abstain"]
            break
        if set(text) != {"error", "action", "except"} or not all(
            isinstance(s, str) and s.strip() for s in text.values()
        ):
            raise ValueError("malformed rule")
        audit = ask(CRITIC, {"rule": text, "scope": word, "evidence": hits})
        safe = approve(audit, {x["i"] for x in hits})
        support = witness([e for e in hits if e["i"] in audit["supported"]], xs)
        bad, good = support or ([], [])
        c = dict(text, when=[word], unless=[], bad=bad, good=good)
        problems = issues(c, hits, xs)
        entry.update(proposal=c, critique=audit, issues=problems)
        if safe and not problems:
            challenge = counterexample(text) or ask(
                CHALLENGE,
                {"scope": word, "action": text["action"], "exception": text["except"]},
            )
            entry["challenge"] = challenge
            entry["accepted"] = challenge_ok(challenge)
        if entry["accepted"]:
            break
        data = dict(
            data,
            previous=text,
            critique=audit,
            issues=problems,
            challenge=entry.get("challenge"),
        )
    return trace


def remaining(used, pending):
    return used + 3 * pending + 3 <= CAP


def run(root, live):
    import ctypes
    import os

    from .review import Reviewer, deck, verify_provider

    xs, sources, buckets = prepare(root)
    if not live:
        return

    class Extractor(Reviewer):
        def __init__(self):
            if os.name != "nt" or ctypes.windll.kernel32.GetConsoleWindow():
                raise RuntimeError("run with pythonw")
            self.provider = verify_provider()
            self.path = root / "calls"
            self.path.mkdir()
            self.client = None
            self.cap = CAP

        def create(self, **params):
            params["max_completion_tokens"] = 4096
            return super().create(**params)

    api = Extractor()
    try:
        failed = []
        for i, examples in enumerate(sources):
            pending = sum(
                bool(scopes(e, xs, h))
                for e, h in zip(sources[i:], buckets[i:], strict=True)
            )
            try:
                trace = discover(
                    api.ask,
                    xs,
                    examples,
                    buckets[i],
                    can_revise=remaining(len(list(api.path.glob("*.claim"))), pending),
                )
            except RuntimeError as exc:
                if not str(exc).startswith("Incomplete provider response"):
                    raise
                failed.append(i)
                trace = [
                    {"accepted": False, "technical_failure": "incomplete_response"}
                ]
            dump(root / f"fold{i}.json", trace)
        dump(
            root / "status.json",
            {
                "state": "reviewed" if not failed else "incomplete",
                "failed_folds": failed,
                "training_steps": 0,
                "decisions": [sha(root / f"fold{i}.json") for i in range(len(buckets))],
                "plan": sha(root / "plan.json"),
            },
        )
    finally:
        receipts = [read(f) for f in api.path.glob("*.json")]
        dump(
            root / "usage.json",
            {
                "model": deck.MODEL,
                "endpoint": deck.GATEWAY,
                "cap": CAP,
                "claims": len(list(api.path.glob("*.claim"))),
                "responses": len(receipts),
                "tokens": sum(r["usage"]["total_tokens"] for r in receipts),
            },
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--live", action="store_true")
    opt = parser.parse_args()
    if not re.fullmatch("contrast128_[a-zA-Z0-9_]+", opt.tag):
        parser.error("run name")
    out = RUN / opt.tag
    if out.exists():
        raise FileExistsError(out)
    try:
        run(out, opt.live)
    except Exception as exc:
        import traceback

        if out.is_dir():
            dump(
                out / "failed.json",
                {
                    "error": type(exc).__name__,
                    "frames": traceback.format_tb(exc.__traceback__),
                },
            )
        raise
