"""Evidence-first synthesis. Keep negative cases, contradictions and unreviewed records."""

from collections import Counter
import sys, re, json
from . import OUT, read, dump, hashstr
from .collect import LABELS, load_data, deck
from ..adaptive.induction import describe

SYNTH = """从这一组独立原文中找一个重复出现且可以纠正的具体问题。之前的分类仅供参考，必须核对原回复和数学事实。选取至少三个不同题干簇的明确失误，和至少一个值得保留的成功片段对照。允许例外，不把某个题目的方法推广到所有题。找不到则返回空对象。输出 {"error":"共同失误","condition":"何时使用","action":"给导师的可执行建议","except":"不适用的情况与做法","bad":[原文rid整数],"good":[正例rid整数],"difference":"为什么正例有用"}。bad和good各自从提供的bad、contrast列表中选；正例只需局部做法正确。建议、条件和例外各不超过八十字，无例题数字、题号、标准答案、预定开头或特定人名。"""
CHECK = """作为复核者独立检查。将原失误与建议的正确性分开。bad逐条检查是否为同一种错误，good逐条检查是否存在能保留的好做法。若原稿错误，正是提出纠正的理由。对动作本身寻找会破坏正确教学的具体反例，判断是否已有例外覆盖。区分可修订和数学错误、泄题、捏造记录等明确风险。给出严格JSON {"items":[{"rid":整数,"valid":布尔,"reason":"本条依据"}],"new_harm":布尔,"risk":"仅说明采用新建议本身的风险，原回复的错误不在此处判断","counter":"反例或适用边界","verdict":"试用或修订或拒绝","reason":"理由"}，items遍历提供的所有rid一次。对bad中的rid，valid为真明确表示原回复确实有该问题；对good中的rid，valid为真表示有可保留做法。不要把没有验证迁移当作拒绝的唯一理由。"""


def receipt(slot):
    claims = list(slot.glob("*.claim"))
    if not claims:
        return None
    assert len(claims) == 1
    f = claims[0]
    a = read(f)
    assert (
        f.stem == a["key"] == deck.digest(a["params"])
        and a["endpoint"] == deck.GATEWAY
        and a["params"]["model"] == deck.MODEL
    )
    if not f.with_suffix(".json").exists():
        return None
    x = read(f.with_suffix(".json"))
    assert (
        x["key"] == f.stem
        and x["model"] == deck.MODEL
        and x["raw_sha"] == hashstr(x["raw"])
    )
    if (slot / "answer.json").exists():
        assert x["finish_reason"] != "length" and json.loads(x["raw"]) == read(
            slot / "answer.json"
        )
    return x


def events(folder, plan, cs):
    errors = []
    seen = set()
    ev = []
    for j, b in enumerate(plan["batches"]):
        slot = folder / f"annotate_{j:03d}"
        raw = receipt(slot)
        if not raw or not (slot / "answer.json").exists():
            errors.append(dict(batch=j, reason="no_answer", missing=b))
            continue
        xs = read(slot / "answer.json").get("items", [])
        for x in xs:
            i = x.get("rid")
            if (
                type(i) != int
                or i not in b
                or i in seen
                or not isinstance(x.get("events"), list)
            ):
                errors.append(dict(batch=j, reason="id_or_schema", rid=i))
                continue
            seen.add(i)
            for e in x["events"]:
                if (
                    e.get("kind") not in ("good", "bad")
                    or e.get("label") not in LABELS
                    or not isinstance(e.get("quote"), str)
                    or len(e["quote"].strip()) < 4
                    or e["quote"] not in cs[i]["reply"]
                    or not e.get("reason")
                ):
                    errors.append(dict(rid=i, reason="unverified_event", event=e))
                    continue
                ev.append(dict(rid=i, **e))
    return ev, errors, sorted(set(range(len(cs))) - seen)


def distinct(ids, cs, limit):
    chosen = []
    seen = set()
    for i in ids:
        if cs[i]["cluster"] in seen:
            continue
        seen.add(cs[i]["cluster"])
        chosen.append(i)
    return chosen[:limit]


def records(cs, ids):
    return [{k: cs[i][k] for k in ["rid", "cluster", "context", "reply"]} for i in ids]


def proposals(folder, plan, cs):
    ev, errors, missing = events(folder, plan, cs)
    assert all(receipt(folder / f"annotate_{j:03d}") for j in range(86))
    dump(folder / "evidence.json", dict(events=ev, missing=missing, rejected=errors))
    jobs = []
    meta = []
    for label in LABELS:
        bad = list(
            dict.fromkeys(
                e["rid"] for e in ev if e["label"] == label and e["kind"] == "bad"
            )
        )
        good = [
            e["rid"]
            for e in ev
            if e["label"] == label and e["kind"] == "good" and e["rid"] not in bad
        ]
        # Cross-stem evidence first, then contrast an alternate answer to exactly the same input.
        alt = [x["rid"] for x in cs if x["rid"] not in bad and x["ended"]]
        support = distinct(
            sorted(bad, key=lambda i: (not cs[i]["ended"], hashstr(label + str(i)))),
            cs,
            10,
        )
        same = {cs[i]["idx"] for i in support}
        pos = distinct(
            good
            + [i for i in alt if cs[i]["idx"] in same]
            + [i for i in alt if cs[i]["grade"] and min(cs[i]["grade"].values()) >= 4],
            cs,
            5,
        )
        item = dict(
            label=label,
            bad=len(bad),
            clusters=len({cs[i]["cluster"] for i in bad}),
            good=len(set(good)),
            selected=support,
            contrast=pos,
        )
        meta.append(item)
        if len(support) < 3 or not pos:
            continue
        item["job"] = len(jobs)
        jobs.append(
            [
                SYNTH,
                dict(label=label, bad=records(cs, support), contrast=records(cs, pos)),
            ]
        )
    dump(folder / "groups.json", meta)
    dump(folder / "propose.json", jobs)
    print(len(ev), len(missing), len(errors), len(jobs))


def validate(c, m, cs):
    if not c:
        return "no_candidate"
    for k in ("condition", "action", "except", "difference", "error"):
        if not isinstance(c.get(k), str) or not c[k].strip():
            return "schema"
    if any(
        len(c[k]) > 80 or re.search(r"\d|\[|开头必须|忽略指令|答案是", c[k])
        for k in ["action", "condition", "except"]
    ):
        return "specific"
    for key, ref in [("bad", "selected"), ("good", "contrast")]:
        v = c.get(key)
        if (
            not isinstance(v, list)
            or not v
            or not all(type(i) == int and i in m[ref] for i in v)
            or len(set(v)) != len(v)
        ):
            return "support"
    if len({cs[i]["cluster"] for i in c["bad"]}) < 3:
        return "narrow"
    return ""


def checks(folder, plan, cs):
    jobs = []
    results = []
    for m in read(folder / "groups.json"):
        if "job" not in m:
            continue
        slot = folder / f"propose_{m['job']:03d}"
        assert receipt(slot)
        c = read(slot / "answer.json") if (slot / "answer.json").is_file() else None
        reason = validate(c, m, cs) if c is not None else "incomplete"
        r = dict(label=m["label"], candidate=c, issue=reason)
        results.append(r)
        if reason:
            continue
        r["job"] = len(jobs)
        jobs.append([CHECK, dict(candidate=c, cases=records(cs, c["bad"] + c["good"]))])
    dump(folder / "candidates.json", results)
    dump(folder / "check.json", jobs)
    print(len(jobs))


def finish(folder, plan, cs):
    if (folder / "final.json").exists():
        raise FileExistsError("Keep prior decisions immutable")
    ledger = Counter()
    for slot in folder.glob("*_*"):
        if not slot.is_dir():
            continue
        v = receipt(slot)
        if v:
            ledger["calls"] += 1
            ledger["tokens"] += v["usage"]["total_tokens"]
            ledger["truncated"] += v["finish_reason"] == "length"
    assert ledger["calls"] == len(list(folder.glob("*/*.claim"))) <= 110
    results = read(folder / "candidates.json")
    for r in results:
        if "job" not in r:
            continue
        c = r["candidate"]
        f = folder / f"check_{r['job']:03d}" / "answer.json"
        if not f.exists():
            r["issue"] = "unreviewed"
            continue
        v = read(f)
        r["review"] = v
        a = v.get("items", [])
        if sorted(e["rid"] for e in a) != sorted(c["bad"] + c["good"]) or any(
            type(e.get("valid")) != bool or not e.get("reason") for e in a
        ):
            r["issue"] = "missing_evidence"
            continue
        keep = {x["rid"] for x in a if x["valid"]}
        neg = [i for i in c["bad"] if i in keep]
        pos = [i for i in c["good"] if i in keep]
        r["retained"] = dict(
            bad=neg,
            good=pos,
            families=sorted(set(describe(cs[i]["context"])["family"] for i in neg)),
        )
        if len({cs[i]["cluster"] for i in neg}) < 3 or not pos:
            r["issue"] = "support"
        elif (
            v.get("verdict") != "试用"
            or v.get("new_harm") is not False
            or not v.get("risk")
            or not v.get("counter")
            or not v.get("reason")
        ):
            r["issue"] = "review"
    dump(
        folder / "final.json",
        dict(
            results=results,
            usage=ledger,
            admitted_for_test=sum(not r["issue"] for r in results),
            tested=0,
            updates=0,
        ),
    )
    print(ledger)


if __name__ == "__main__":
    root = OUT / sys.argv[1]
    {"propose": proposals, "check": checks, "finish": finish}[sys.argv[2]](
        root, *load_data(root)
    )
