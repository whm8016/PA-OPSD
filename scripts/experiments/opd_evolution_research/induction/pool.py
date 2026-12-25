"""Build a training-only archive. Keep every distinct answer, including repeats of one stem."""

import sys, re
from collections import Counter, defaultdict
from . import (
    OUT,
    SOURCE,
    BASE,
    PARENT,
    ROOT,
    sha,
    rows,
    dump,
    line,
    inputs,
    decode,
)


def allowed(x, reserved, current, shown):
    return (
        not x["image"]
        and x["idx"] not in reserved
        and x["cluster"] not in shown
        and not current.intersection(x["prior"])
    )


def prepare(out):
    out.mkdir(exist_ok=False)
    data, _ = inputs()
    manifest = SOURCE / "samples.jsonl"
    assert (
        sha(manifest)
        == "4896ebbbf3fd02fe3c190bfbfb33a093e2b78efa6a4d817a90929f35799982f5"
    )
    reserved = [v for v in rows(manifest) if not v["role"].endswith("_source")]
    assert len(reserved) == 116
    for v in rows(manifest):
        assert all(v[k] == data[v["idx"]][k] for k in ["id", "q", "cluster", "prior"])
    ids = {v["idx"] for v in reserved}
    current = {v["cluster"] for v in reserved}
    shown = current.union(*[v["prior"] for v in reserved])
    blocked = {x["q"] for x in data if x["cluster"] in current}
    permitted = {x["idx"] for x in data if allowed(x, ids, current, shown)}
    match = defaultdict(list)
    for x in data:
        match[tuple(x["ids"])].append(x)
    seen = {}
    stats = {}
    hashes = {}

    def include(f, grade=None):
        counts = Counter()
        hashes[str(f)] = sha(f)
        for j, t in enumerate(rows(f)):
            counts["all"] += 1
            hits = match.get(tuple(t["prompt"]), [])
            if grade is not None:
                hits = [x for x in hits if x["idx"] == t["idx"]]
            if t.get("id"):
                hits = [x for x in hits if x["id"] == t["id"]]
            if len(hits) != 1:
                counts["other_prompt"] += 1
                continue
            x = hits[0]
            i = x["idx"]
            assert t.get("id", x["id"]) == x["id"] and t.get("q", x["q"]) == x["q"]
            body = decode(t["tokens"]).removesuffix("<|im_end|>")
            assert body == t.get("content", t.get("response", "")).removesuffix(
                "<|im_end|>"
            )
            key = (i, body)
            if i not in permitted or blocked.intersection(
                re.findall(r"\[(\d+)\]", body)
            ):
                counts["reserved_or_image"] += 1
                continue
            ended = t["tokens"][-1] == 151645
            if grade is None and not ended:
                counts["partial"] += 1
                continue
            if grade is not None:
                assert t["idx"] == i and grade[i]["scores"] and t["arm"] == "P"
            z = seen.setdefault(
                key,
                dict(
                    idx=i,
                    q=x["q"],
                    cluster=x["cluster"],
                    tags=x["tags"],
                    context=x["public"][1]["content"],
                    reply=body,
                    ended=ended,
                    origins=[],
                    grade=None,
                ),
            )
            if grade is not None:
                z["grade"] = grade[i]["scores"]
            counts["duplicate" if z["origins"] else "unique"] += 1
            z["origins"].append([str(f), j + 1])
        stats[str(f)] = counts

    for r in (1, 2):
        g = SOURCE / f"attempt_20261219_182703_288701/r{r}_review/source/grades.jsonl"
        hashes[str(g)] = sha(g)
        include(
            SOURCE / f"r{r}_source/result/outputs.jsonl", {v["idx"]: v for v in rows(g)}
        )
    r = BASE / "grounded_replication_20261216_r1"
    for folder in (
        PARENT,
        PARENT.parent / "route",
        r / "joint314",
        r / "joint2718",
        r / "nodemo42",
        BASE / "grounded_replication_20261216_r2/fixed42",
        *(
            ROOT / k / "result"
            for k in ("fit4201", "fit31401", "g2fit4201", "g2fit31402")
        ),
    ):
        include(folder / "rollouts.jsonl")
    cases = list(seen.values())
    for n, c in enumerate(cases):
        c["rid"] = n
        line(out / "cases.jsonl", c)
    people = defaultdict(list)
    for v in cases:
        people[v["idx"]].append(v["rid"])
    # Keep each student together where possible, cap request length.
    batches = []
    buf = []
    for i, rs in sorted(people.items()):
        if len(buf) + len(rs) > 6 and buf:
            batches.append(buf)
            buf = []
        buf.extend(rs)
        while len(buf) >= 6:
            batches.append(buf[:6])
            buf = buf[6:]
    if buf:
        batches.append(buf)
    assert sorted(j for b in batches for j in b) == list(range(len(cases)))
    budget = len(batches) + 24
    summary = dict(
        n=len(cases),
        students=len(people),
        clusters=len({x["cluster"] for x in cases}),
        original=sum(bool(x["grade"]) for x in cases),
        batches=len(batches),
        cap=budget,
        api=0,
    )
    dump(
        out / "plan.json",
        dict(
            summary=summary,
            counts=stats,
            sha=hashes,
            batches=batches,
            cases=sha(out / "cases.jsonl"),
            shared_prompts=sum(len(v) > 1 for v in match.values()),
            split=sha(manifest),
            model="deepseek-v4-flash",
            reserved=len(reserved),
        ),
    )
    print(summary)


if __name__ == "__main__":
    prepare(OUT / sys.argv[1])
