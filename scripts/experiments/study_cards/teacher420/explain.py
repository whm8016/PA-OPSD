"""Publish an explanatory view, preserving both the source data and the frozen evaluation."""

import sys, json, csv, shutil
from collections import Counter
from .panel import p, root, ss, it, pr, ev, read, obj, sha, dump, here

sources = {
    "当前题逐题编码": "此题也在当前题清单，采用此次逐题整理的结构",
    "补充历史题编码": "此次根据历史题面补写结构",
    "原表结构": "直接沿用旧数学结构表",
}
modes = {
    "逐对撰写": "为这两题单独写的说明",
    "规则归并": "根据预定题型和步骤规则生成的说明",
}


def tier(k):
    if k == "暂停使用":
        return "材料有疑问，停用"
    if k == "同簇复现":
        return "同模板，未纳入跨题迁移"
    if k == "局部步骤":
        return "只共享部分步骤，需另行判断"
    return "有具体对照点，仍需核查"


def export(out):
    plan = root / "plan02"
    assert sha(plan / "cases.jsonl") == obj(plan / "plan.json")["cases"]
    assert all(
        sha(f) == obj(plan / "plan.json")["files"][str(f)] for f in p.glob("*.jsonl")
    )
    cases = {x["row"]: x for x in read(plan / "cases.jsonl")}
    counts = Counter()
    people = []
    edges = []
    for (a, q), z in pr.items():
        edges.append(
            [
                a,
                q,
                tier(z["kind"]),
                z["kind"],
                it[a]["stem"],
                it[q]["stem"],
                it[a]["relation"],
                it[q]["relation"],
                z["shared"],
                z["delta"],
                modes[z["mode"]],
                sources[it[a]["source"]],
                sources[it[q]["source"]],
                z["ask"],
                it[a]["status"],
                it[q]["status"],
            ]
        )
    with (out / "题对关系与编写方式.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "旧题号",
                "本题号",
                "能否用于跨题类比",
                "主要差别或联系（原标签）",
                "旧题",
                "本题",
                "旧题数学式或条件",
                "本题数学式或条件",
                "可能借用的思路",
                "本题哪里变了",
                "这段关系如何写成",
                "旧题结构如何取得",
                "本题结构如何取得",
                "建议追问（非实测）",
                "旧题单题核查",
                "本题单题核查",
            ]
        )
        w.writerows(edges)

    def choose(t, prefer):
        def rank(j):
            z = pr[j, t["current"]]
            return (
                z["kind"] != "同一步骤",
                prefer and z["mode"] != "逐对撰写",
                z["kind"] == "局部步骤",
                -ev[t["row"], j]["evidence"][-1]["position"],
            )

        return min(t["positive"], key=rank) if t["positive"] else None

    for t in ss:
        i = t["row"]
        q = t["current"]
        c = cases.get(i)
        b = choose(t, True)
        alt = choose(t, False)
        assert b == (t["positive"][0] if t["positive"] else None)
        if c:
            assert c["new"] == b and c["sample_id"] == t["sample_id"]
        if b:
            counts["has_positive"] += 1
            counts["partial_first"] += pr[b, q]["kind"] == "局部步骤"
        if b != alt:
            counts["changed_rank"] += 1
            counts["changed_in_panel"] += c is not None
        if c:
            counts["partial_in_panel"] += pr[b, q]["kind"] == "局部步骤"
        hist = []
        for old in t["candidate_ids"]:
            z = pr[old, q]
            e = ev[i, old]
            status = "、".join(
                str(x["position"]) + (" 对" if x["correct"] else " 错")
                for x in e["evidence"]
            )
            hist.append(
                dict(
                    id=old,
                    stem=it[old]["stem"],
                    expr=it[old]["relation"],
                    source=sources[it[old]["source"]],
                    status=status,
                    use=e["use"],
                    mode=modes[z["mode"]],
                    kind=z["kind"],
                    tier=tier(z["kind"]),
                    shared=z["shared"],
                    delta=z["delta"],
                    ask=z["ask"],
                )
            )
        people.append(
            dict(
                i=i,
                q=q,
                stem=it[q]["stem"],
                expr=it[q]["relation"],
                hist=hist,
                positive=t["positive"],
                best=b,
                alt=alt,
                peer=c["peer"] if c else None,
                old=c["old"] if c else None,
                focus=c["focus"] if c else None,
            )
        )
    assert (
        len(edges) == 591
        and len(people) == 420
        and sum(len(x["hist"]) for x in people) == 1361
    )
    with (out / "逐人旧题与排序.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "训练行号",
                "本题号",
                "进入候选的正确旧题",
                "现有第一候选",
                "取消单独撰写优先后的第一候选",
                "本轮32人用到的原卡对照题",
                "配对行号（只互换问题重点）",
                "依据本人题对拟的提示",
            ]
        )
        for x in people:
            w.writerow(
                [
                    x["i"],
                    x["q"],
                    "、".join(x["positive"]),
                    x["best"],
                    x["alt"],
                    x["old"],
                    x["peer"],
                    x["focus"],
                ]
            )
    dump(
        out / "audit.json",
        dict(
            counts=counts,
            changed=[x["i"] for x in people if x["best"] != x["alt"]],
            plan=sha(plan / "plan.json"),
            api=0,
            updates=0,
        ),
    )
    page = (
        (here / "explain.html")
        .read_text(encoding="utf-8-sig")
        .replace(
            "__DATA__", json.dumps(people, ensure_ascii=False).replace("<", "\\u003c")
        )
    )
    (out / "题对关系怎么读.html").write_text(page, encoding="utf8")
    for f in ("explain.py", "explain.html"):
        shutil.copy2(here / f, out / f)
    print(counts)


if __name__ == "__main__":
    out = root / sys.argv[1]
    out.mkdir()
    export(out)
