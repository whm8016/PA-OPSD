"""Post-generation diagnostics only. No reference drives the prompt or retrieval."""

import csv, json, re, sys, shutil
from collections import Counter
from .panel import root, raw, read, obj, dump, ss, sha, it, ev, pr, src
from ...diagnoser_evidence.evidence import fields


def diagnostic(out):
    plan = root / "plan02"
    v = obj(root / "gpu02/verified.json")
    assert (
        sha(plan / "plan.json") == v["plan"]
        and sha(src) == obj(plan / "plan.json")["files"][str(src)]
    )
    result = []
    for c in read(plan / "cases.jsonl"):
        i = c["row"]
        q = c["qid"]
        s = ss[i - 1]
        r = raw[i - 1]
        assert r["sample_id"] == s["sample_id"] == c["sample_id"] and q == s["current"]
        label = json.loads(r["messages"][-1]["content"])["content"]
        h = (
            r["messages"][1]["content"]
            .split("### INTERACTION HISTORY\n")[1]
            .split("### CURRENT QUESTION\n")[0]
        )
        hist = [fields(w) for w in re.split(r"\n\n(?=\[\d+\]\n)", h.strip())]
        for a in dict.fromkeys(re.findall(r"\[(\d+)\]", label)):
            hits = [(j, v) for j, v in enumerate(hist, 1) if v["qid"] == a]
            assert hits and a != q
            pos = [str(j) + v["result"] for j, v in hits]
            times = [v["date"].isoformat() for _, v in hits]
            if min(times) == s["cutoff"]:
                status = "与当前题同刻，不作在先证据"
                assert (i, a) not in ev
            elif (i, a) not in ev:
                status = "历史中有，跨题表漏选"
                assert min(times) < s["cutoff"] and (a, q) not in pr
            else:
                status = ev[i, a]["use"]
                if status == "暂不引用":
                    status = pr[a, q]["kind"]
            result.append(
                [
                    i,
                    q,
                    a,
                    it[a]["stem"],
                    "、".join(pos),
                    "、".join(times),
                    s["cutoff"],
                    status,
                ]
            )
    with (out / "参考回复显式题号核查.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "训练行",
                "当前题",
                "参考回复提到的题号",
                "旧题",
                "位置与正误",
                "记录时刻",
                "本题时刻",
                "候选表处理",
            ]
        )
        w.writerows(result)
    info = dict(
        plan=v["plan"],
        reference=sha(src),
        n=32,
        rows_with_ids=len(set(z[0] for z in result)),
        mentions=len(result),
        status=Counter(z[-1] for z in result),
        api=0,
    )
    dump(out / "status.json", info)
    print(info)


if __name__ == "__main__":
    out = root / sys.argv[1]
    out.mkdir()
    shutil.copy2(__file__, out / "reference_check.py")
    diagnostic(out)
