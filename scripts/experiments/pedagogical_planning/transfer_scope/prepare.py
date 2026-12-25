"""Build a public-only deployment view. Teacher-only labels in a separate file."""

import itertools
import re
from collections import Counter

import numpy as np

from .common import LABELS, emb, go, inputs, lines, load, new, read, write


def clean(e):
    return re.sub(
        r"^(单选|填空|解答|多选):\s*|\$",
        "",
        re.sub(r"question_\d+-image_\d+", "图", e["body"]),
    ).strip()


def sim(a, b):
    return len(a & b) / max(1, len(a | b))


def form(e):
    t = clean(e).split("\nA:")[0]
    t = re.sub(r"\d+(?:\.\d+)?", "N", t)
    clauses = re.split(r"[，。；,;．？！\n]", t)
    return (
        set(itertools.pairwise(t)),
        set(itertools.pairwise("".join(clauses[-2:]))),
        set(
            re.findall(
                "计算|求值|多少|极|一共|最|如果|改变|现在|原来|至少|至多|不同|哪|画|判断|方法|正确|错误|相等|面积|周长|图|个|元|米|人|天|倍|比|余数|相遇|规定|不经过|经过|分成|按照|规律|和|差|商|大于|小于|以上|以下|各|每|一半|翻|组合|分别",
                t,
            )
        ),
        t.count("N"),
        len(t),
    )


def pair(a, b):
    x, y = a["form"], b["form"]
    common = a["tags"] & b["tags"]
    return [
        float((a["v"] * b["v"]).sum()),
        sim(a["tags"], b["tags"]),
        len(common),
        len(common) / max(1, len(a["tags"])),
        sim(a["ops"], b["ops"]),
        sim(a["grams"], b["grams"]),
        *[sim(x[i], y[i]) for i in range(3)],
        len(x[2] - y[2]),
        len(y[2] - x[2]),
        x[3] - y[3],
        np.log((1 + x[4]) / (1 + y[4])),
        a["body"][:2] == b["body"][:2],
        "image_" in a["body"],
        "image_" in b["body"],
        a["seen"],
        b["seen"],
    ]


def stats(h, c):
    r = [e for e in h if c["tags"] & e["tags"]]
    n = len(r)
    k = sum(e["ok"] for e in r)
    acc = round(k / n, 2) if n else -1
    gap = next(((c["date"] - e["date"]).days for e in r[::-1] if e["ok"]), -1)
    last = (c["date"] - r[-1]["date"]).days if r else -1
    streak = len(list(itertools.takewhile(lambda e: e["ok"], reversed(r))))
    return [
        n,
        k,
        acc,
        gap,
        last,
        streak,
        k / n if n else -1,
        len(c["tags"]),
        n - k,
        sum(e["qid"] == c["qid"] for e in h),
        sum(e["ok"] for e in h[-10:]) / 10,
        sum(e["ok"] for e in h) / max(1, len(h)),
        sum(e["ok"] for e in r[-3:]) / max(1, min(3, n)),
        n == 0,
        acc < 0.5,
        acc == 0.5,
        acc > 0.8 and gap > 4,
    ]


def run(out):
    bank = dict(
        zip(load(emb / "texts.json"), np.load(emb / "embedding.npy"), strict=True)
    )
    v0 = np.zeros_like(next(iter(bank.values())))

    def decorate(e):
        t = clean(e)
        e.update(seen=t in bank, v=bank.get(t, v0), form=form(e))

    rows = []
    texts = []
    vec = []
    dims = []
    events = []
    teachers = []
    stats1 = []
    stats2 = []
    table = {(v["current"], v["old"]): v for v in read(new / "pairs.jsonl")}
    idx = {}
    raw = []
    for j, (r, h, c, t) in enumerate(inputs()):
        n = r["n"]
        decorate(c)
        assert c["seen"]
        vec.append(c["v"])
        texts.append(clean(c))
        rows.append(r)
        stats1.append(stats(h, c))
        stats2.append(stats(h[:n], c))
        dims.append(
            [
                c["form"][3],
                c["form"][4],
                len(c["ops"]),
                int("image_" in c["body"]),
                len(c["form"][2]),
                len(c["tags"]),
            ]
        )
        if t:
            teachers.append({"id": r["id"], "d": LABELS.index(t[0]), "memory": t[1]})
        raw.append(
            {
                "id": r["id"],
                "hist": [
                    {
                        "q": e["qid"],
                        "tags": e["concepts"],
                        "ok": e["ok"],
                        "time": e["date"].isoformat(),
                        "body": e["body"],
                    }
                    for e in h + [c]
                ],
            }
        )
        for i, e in enumerate(h[:n]):
            a, b = c["qid"], e["qid"]
            if a == b:
                continue
            if not e["tags"] & c["tags"] and not (j < 420 and (a, b) in table):
                continue
            decorate(e)
            f = pair(c, e)
            if j < 420 and (a, b) in table:
                if (a, b) in idx:
                    assert idx[a, b] == f
                idx[a, b] = f
            if e["tags"] & c["tags"]:
                events.append(
                    [j, i, e["ok"], (c["date"] - e["date"]).total_seconds() / 86400, *f]
                )
    assert len(idx) == len(table) == 931
    lines(out / "samples.jsonl", rows)
    lines(out / "public.jsonl", raw)
    lines(out / "supervision.jsonl", teachers)
    lines(
        out / "pairs.jsonl",
        [
            {"current": a, "old": b, "review": u["kind"], "features": idx[a, b]}
            for (a, b), u in table.items()
        ],
    )
    np.savez_compressed(
        out / "public.npz",
        prefix=stats1,
        strict=stats2,
        sem=vec,
        text=texts,
        shape=dims,
        events=np.array(events),
    )
    cover = {
        "n": len(rows),
        "labels": len(teachers),
        "pairs": Counter(u["kind"] for u in table.values()),
        "current_embeddings": len(vec),
        "pair_both_embeddings": sum(int(f[-1] and f[-2]) for f in idx.values()),
        "events": len(events),
        "event_embeddings": sum(int(e[-1]) for e in events),
    }
    write(out / "coverage.json", cover)
    print(cover)


if __name__ == "__main__":
    go(run)
