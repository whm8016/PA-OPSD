"""Narrow, inspectable surface counts. No semantic score, no generated repairs."""

import sys
from collections import Counter
from .task import *
from ..study_cards.classifier_content import unpack

YES = re.compile(
    r"^(?:这道题|这题|那道题|这道|那题|题|里|中|时|的|上|里面|当中|的时候|那次|你|就|已经|，|又|都|也|做得|做的|表现得|表现的|表现|得|可|非常|很|特别|真|相当|十分|太|还|十分地|真是){0,10}(?:棒|出色|不错|掌握了|做对了|答对了|做得好|做得对|很优秀)"
)
PRE = re.compile(
    r"(?:做对|答对)(?:过|了|的|那道|这道|第|题|是|就是|像|，|：|过的|的那道|的题目|（|\s){0,6}$"
)


def audit(public, text, history):
    current, good, bad = facts(public)
    rec = []
    for m in REF.finditer(text):
        if m[1] == current:
            continue
        a = text[max(0, m.start() - 16) : m.start()]
        b = text[m.end() : m.end() + 25]
        yes = YES.match(b) or PRE.search(a)
        past = [t for t in history if q(t) == m[1] and date(t) < date(split(public)[0])]
        complete = {t[-2:] for t in past}
        rec.append(
            dict(
                old=m[1],
                claim=bool(yes),
                span=yes[0] if yes else "",
                excerpt=a + m[0] + b,
                wrong=m[1] in bad,
                good=m[1] in good,
                confirmed=complete == {"错误"},
                prior=sorted(complete),
            )
        )
    return rec


def run(o, out, mode):
    out.mkdir()
    raw = rows(o.parent / "gold_evidence_first/inputs_v1/dev_prompts.jsonl")
    hist = [unpack(r)[1] for r in raw]
    d = rows(o / "panel02/dev.jsonl")
    prior = o.parent / "harness_cross_20261216_r1"
    prior_cases = rows(prior / "extra01/paired.jsonl")

    def collect(key, inputs, content):
        c = Counter()
        for i, (r, z, h) in enumerate(zip(inputs, content, hist, strict=True)):
            assert r["id"] == raw[i]["sample_id"] == z["id"]
            rec = audit(r, z["content"], h)
            profile = dict(
                n=1,
                mentions=int(bool(rec)),
                positive=int(any(t["claim"] for t in rec)),
                positive_good=int(any(t["claim"] and t["good"] for t in rec)),
                positive_wrong=int(any(t["claim"] and t["wrong"] for t in rec)),
                positive_wrong_full=int(
                    any(t["claim"] and t["wrong"] and t["confirmed"] for t in rec)
                ),
                all_claims_checked=int(
                    any(t["claim"] for t in rec)
                    and all(t["good"] for t in rec if t["claim"])
                ),
            )
            add(out / (key + ".jsonl"), dict(i=i + 1, **profile, excerpts=rec))
            c.update(profile)
        return dict(c)

    summary = {}
    if mode == "archive":
        panels = rows(prior / "panel.jsonl") + rows(prior / "extra.jsonl")
        for v in "ABRE":
            public = [a for a in panels if a["arm"] == v]
            content = [dict(id=x["id"], content=x[v]["text"]) for x in prior_cases]
            summary[v] = collect(v, public, content)
    elif mode == "trained":
        for arm in ["start", "live", "fixed", "random", "rule"]:
            for v in "ATB":
                key = arm + "_" + v
                summary[key] = collect(
                    key, [r[v] for r in d], rows(o / "read01/result" / (key + ".jsonl"))
                )
    else:
        raise ValueError
    write(out / "summary.json", summary)
    for k, c in summary.items():
        print(k, *c.values())


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
